"""Module containing the pipeline for preprocessing image file"""
import math
import pathlib
import sys
import os
from multiprocessing import Pool, cpu_count
from functools import partial
import threading
from queue import Queue

import click
import h5py
import pydicom as pdc
from tqdm import tqdm
import numpy as np
from pydicom.pixel_data_handlers.util import apply_modality_lut
import gc

# Tối ưu cho H100 SXM - Giảm thread count để tránh contention
os.environ['OMP_NUM_THREADS'] = '32'  # Giảm xuống để tránh thrashing
os.environ['MKL_NUM_THREADS'] = '32'

sys.path.append(pathlib.Path.cwd().as_posix())
from src.data.preprocess.lib.image import (
    extract_patient_dicom_path,
)
from src.data.preprocess.lib.utils import (
    patient_number_zfill_range,
)

# Disable pydicom warnings for speed
import warnings
warnings.filterwarnings("ignore")

def process_single_dicom_fast(patient_img):
    """Process a single DICOM file with optimizations"""
    try:
        # Read DICOM with minimal overhead
        ds = pdc.dcmread(patient_img["path"], force=True, stop_before_pixels=False)
        
        # Fast HU conversion
        pixel_array = ds.pixel_array
        if hasattr(ds, 'RescaleSlope') and hasattr(ds, 'RescaleIntercept'):
            # Direct calculation is faster than apply_modality_lut
            slope = float(ds.RescaleSlope)
            intercept = float(ds.RescaleIntercept)
            hu = (pixel_array.astype(np.float32) * slope + intercept).astype(np.int16)
        else:
            hu = apply_modality_lut(pixel_array, ds).astype(np.int16)
        
        return patient_img["idx"], hu
    except Exception as e:
        return None

def process_patient_batch(args):
    """Process a batch of patients efficiently"""
    patient_data_batch, start_idx, end_idx = args
    results = {}
    
    for patient_num, patient_img_list in list(patient_data_batch.items())[start_idx:end_idx]:
        if not patient_img_list:
            continue
            
        # Read sample for metadata - only once per patient
        try:
            sample_ds = pdc.dcmread(patient_img_list[0]["path"], force=True, stop_before_pixels=True)
            px = getattr(sample_ds, 'PixelSpacing', [1.0, 1.0])
            th = getattr(sample_ds, 'SliceThickness', 1.0)
        except Exception:
            continue
            
        patient_data = {
            'metadata': {'pxl_spc': px, 'slc_thc': th},
            'images': {}
        }
        
        # Process images for this patient
        for patient_img in patient_img_list:
            result = process_single_dicom_fast(patient_img)
            if result is not None:
                idx, hu_data = result
                patient_data['images'][idx] = hu_data
        
        if patient_data['images']:
            results[patient_num] = patient_data
    
    return results

def write_h5_optimized(h5_file_path, patient_data_dict):
    """Write HDF5 file with optimized settings"""
    # Optimized HDF5 settings for NVMe SSD
    with h5py.File(
        h5_file_path, 
        "w",
        rdcc_nbytes=256*1024*1024,  # 256MB cache for H100
        rdcc_nslots=10007,          # Prime number for better hashing
        libver='latest'             # Use latest HDF5 format
    ) as file:
        
        for patient_num, patient_data in patient_data_dict.items():
            g_pat = file.create_group(f"{patient_num}")
            
            # Write metadata
            metadata = patient_data['metadata']
            g_pat.create_dataset("pxl_spc", data=metadata['pxl_spc'])
            g_pat.create_dataset("slc_thc", data=metadata['slc_thc'])
            
            g_img = g_pat.create_group("img")
            
            # Sort images by index for better compression
            sorted_images = sorted(patient_data['images'].items(), key=lambda x: int(x[0]))
            
            for idx, hu_data in sorted_images:
                g_one = g_img.create_group(str(idx))
                g_one.create_dataset(
                    "img_hu",
                    data=hu_data,
                    compression="lzf",      # Faster than gzip
                    shuffle=True,
                    chunks=True,
                    fletcher32=False        # Disable checksum for speed
                )

def extract_patient_dicom_data_to_h5(
    project_root_path: pathlib.Path, batch_step: int, sample: bool
):
    """Ultra-fast pipeline function - single-threaded for simplicity"""
    
    data_path = os.getenv('DATA_PATH')
    if data_path:
        gated_path = pathlib.Path(data_path) / "Gated_release_final"
    else:
        gated_path = list(project_root_path.parent.rglob("Gated_release_final"))[0]
    
    if not gated_path.exists():
        raise FileNotFoundError(f"Gated_release_final folder not found at: {gated_path}")

    print("Extracting DICOM paths...")
    sorted_patient_image_dict = extract_patient_dicom_path(gated_path)
    max_patient_num = int(list(sorted_patient_image_dict.keys())[-1])
    total_batch = math.ceil(max_patient_num / batch_step)

    out_dir = project_root_path / "data" / "interim" / "image_h5"
    out_dir.mkdir(parents=True, exist_ok=True)
    h5_index_file_path = out_dir / "index.h5"
    
    # Clean start
    if h5_index_file_path.exists():
        h5_index_file_path.unlink()

    print(f"Processing {total_batch} batches with {batch_step} patients each...")
    
    # Process batches sequentially - much faster than multiprocessing overhead
    for batch_num in tqdm(range(total_batch), desc="Processing batches"):
        patient_num_in_batch = patient_number_zfill_range(
            (batch_step + 1) * batch_num, 
            batch_step * (batch_num + 1) + batch_num
        )

        h5_file_path = out_dir / f"dicom-image-patient-{patient_num_in_batch[0]}-{patient_num_in_batch[-1]}.h5"
        
        # Process patients directly without multiprocessing
        all_results = {}
        
        for patient_num in tqdm(patient_num_in_batch, desc="Processing patients", leave=False):
            patient_img_list = sorted_patient_image_dict.get(patient_num)
            if not patient_img_list:
                continue
                
            # Read sample for metadata
            try:
                sample_ds = pdc.dcmread(patient_img_list[0]["path"], force=True, stop_before_pixels=True)
                px = getattr(sample_ds, 'PixelSpacing', [1.0, 1.0])
                th = getattr(sample_ds, 'SliceThickness', 1.0)
            except Exception:
                continue
                
            patient_data = {
                'metadata': {'pxl_spc': px, 'slc_thc': th},
                'images': {}
            }
            
            # Process images for this patient
            for patient_img in patient_img_list:
                result = process_single_dicom_fast(patient_img)
                if result is not None:
                    idx, hu_data = result
                    patient_data['images'][idx] = hu_data
            
            if patient_data['images']:
                all_results[patient_num] = patient_data
        
        # Write to HDF5
        if all_results:
            write_h5_optimized(h5_file_path, all_results)
            
            # Update index file
            with h5py.File(h5_index_file_path, "a") as index_file:
                for patient_num in all_results.keys():
                    link_name = f"/{patient_num}"
                    if link_name not in index_file:
                        index_file[link_name] = h5py.ExternalLink(
                            h5_file_path.name, f"/{patient_num}"
                        )
        
        # Memory cleanup
        del all_results
        gc.collect()
        
        if sample:
            break

    print("Processing completed!")

@click.command()
@click.option("-b", "--batch", type=click.INT, help="Patient Batch Size", default=50)
@click.option("-s", "--sample", type=click.BOOL, help="Sample Mode", default=False)
@click.option("--workers", type=click.INT, help="Number of worker processes", default=None)
def preprocess_image_pipeline(batch, sample, workers):
    """
    Optimized CLI interface for image pipeline
    """
    if workers:
        os.environ['OMP_NUM_THREADS'] = str(workers)
        
    project_root_path = pathlib.Path.cwd()
    extract_patient_dicom_data_to_h5(project_root_path, batch_step=batch, sample=sample)

if __name__ == "__main__":
    preprocess_image_pipeline()