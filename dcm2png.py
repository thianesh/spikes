import os
import sys
import argparse
import pydicom
import numpy as np
from PIL import Image

def load_and_sort_dicoms(input_dir):
    """
    Reads all .dcm files and sorts them by their spatial position (Z-axis).
    This ensures image_01 is the top of the head and image_99 is the bottom.
    """
    dicom_files = []
    skipped_count = 0
    
    print(f"Reading DICOMs from: {input_dir}")
    
    for fname in os.listdir(input_dir):
        if fname.lower().endswith('.dcm'):
            full_path = os.path.join(input_dir, fname)
            try:
                ds = pydicom.dcmread(full_path)
                
                # Check if this DICOM has pixel data
                if not hasattr(ds, 'pixel_array'):
                    print(f"Skipping {fname}: No pixel data (might be metadata-only or structured report)")
                    skipped_count += 1
                    continue
                
                # We need ImagePositionPatient to sort spatially. 
                # If missing, we fall back to InstanceNumber (less reliable but usually works).
                if hasattr(ds, 'ImagePositionPatient'):
                    z_pos = float(ds.ImagePositionPatient[2])
                else:
                    z_pos = float(ds.InstanceNumber) if hasattr(ds, 'InstanceNumber') else 0
                
                dicom_files.append((z_pos, ds))
            except Exception as e:
                print(f"Skipping {fname}: {e}")
                skipped_count += 1

    if skipped_count > 0:
        print(f"Skipped {skipped_count} file(s) without pixel data")
    
    # Sort based on the Z position we extracted
    dicom_files.sort(key=lambda x: x[0])
    return [d[1] for d in dicom_files]

def normalize_pixel_array(ds):
    """
    Converts raw DICOM data (often 12-bit or 16-bit) to viewable 8-bit (0-255).
    """
    data = ds.pixel_array.astype(float)
    
    # Handle RescaleSlope and RescaleIntercept (Hounsfield Units conversion)
    # This is critical for CT, sometimes relevant for MRI
    slope = getattr(ds, 'RescaleSlope', 1)
    intercept = getattr(ds, 'RescaleIntercept', 0)
    data = (data * slope) + intercept

    # Normalize to 0-255 range
    if data.max() == data.min():
        return np.zeros_like(data).astype(np.uint8)
        
    normalized = (data - data.min()) / (data.max() - data.min()) * 255.0
    return normalized.astype(np.uint8)

def main():
    parser = argparse.ArgumentParser(description="Convert a DICOM series to a folder of PNG images.")
    parser.add_argument("input_dir", help="Path to the folder containing .dcm files")
    parser.add_argument("output_dir", help="Path where PNGs will be saved")
    
    args = parser.parse_args()

    # Create output directory if it doesn't exist
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    # 1. Load and Sort
    slices = load_and_sort_dicoms(args.input_dir)
    
    if not slices:
        print("No valid DICOM files found.")
        return

    print(f"Found {len(slices)} slices. Converting...")

    # 2. Convert Loop
    for i, ds in enumerate(slices):
        try:
            # Create a filename like "slice_001.png"
            out_name = f"slice_{str(i+1).zfill(3)}.png"
            out_path = os.path.join(args.output_dir, out_name)
            
            # Convert pixel data
            img_data = normalize_pixel_array(ds)
            img = Image.fromarray(img_data)
            
            # Save
            img.save(out_path)
            
            # Simple progress indicator
            sys.stdout.write(f"\rConverted {i+1}/{len(slices)}")
            sys.stdout.flush()
            
        except Exception as e:
            print(f"\nError converting slice {i}: {e}")

    print(f"\n\nSuccess! Images saved to: {args.output_dir}")

if __name__ == "__main__":
    main()