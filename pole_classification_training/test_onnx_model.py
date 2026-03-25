     

import os
import pandas as pd
import re
from tqdm import tqdm
import openpyxl

# ===== CONFIGURATION =====
PREDICTIONS_BASE = r"/drive2/Workspace/Athmika/pole_classification/pole_classification_training/Workspacepredictions/Athmika/pole_classification"
OUTPUT_EXCEL = r"/drive2/Workspace/Athmika/pole_classification/pole_classification_training/prediction_results.xlsx"

# Folders to process (only measurable and not_measurable)
FOLDERS_TO_PROCESS = [
    'measurable',
    'not_measurable'
]

def extract_pole_id(filename):
    """
    Extract pole ID from filename like: 6_29086e0a-e219-4aaf-a4b3-d2bfc8d86851_right_34.3544976600888_-92.8137503125283_centered.jpg
    Returns: 29086e0a-e219-4aaf-a4b3-d2bfc8d86851
    """
    try:
        # Pattern to match UUID (8-4-4-4-12 format)
        uuid_pattern = r'[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}'
        match = re.search(uuid_pattern, filename, re.IGNORECASE)
        if match:
            return match.group()
        else:
            # Alternative: try to extract between first underscore and "_right"
            parts = filename.split('_')
            if len(parts) >= 3:
                return parts[1]  # Second part after splitting by underscore
            else:
                return "unknown"
    except Exception as e:
        print(f"Error extracting pole ID from {filename}: {e}")
        return "unknown"

def get_full_image_path(relative_path):
    """
    Convert relative path to full path format
    """
    # Replace with your actual base path structure
    base_path = r"/drive2/Workspace/Athmika/pole_classification/pole_classification_training/cropped_images"
    
    # Extract side (right/left) from filename
    filename = os.path.basename(relative_path)
    if '_right_' in filename:
        side = 'right'
    elif '_left_' in filename:
        side = 'left'
    else:
        side = 'unknown'
    
    # Construct full path
    full_path = os.path.join(base_path, side, filename)
    return full_path

def process_predictions():
    """
    Process all images in measurable and not_measurable folders and create Excel report
    """
    print(" Processing predictions and creating Excel report...")
    
    # Collect all data
    all_data = []
    
    for folder_name in FOLDERS_TO_PROCESS:
        folder_path = os.path.join(PREDICTIONS_BASE, folder_name)
        
        if not os.path.exists(folder_path):
            print(f"  Folder not found: {folder_path}")
            continue
        
        # Get all image files in the folder
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        image_files = []
        
        for file in os.listdir(folder_path):
            if any(file.lower().endswith(ext) for ext in image_extensions):
                image_files.append(file)
        
        print(f" Processing {folder_name}: {len(image_files)} images")
        
        # Process each image
        for filename in tqdm(image_files, desc=f"Processing {folder_name}"):
            try:
                # Extract pole ID
                pole_id = extract_pole_id(filename)
                
                # Get relative path in predictions folder
                relative_path = os.path.join(folder_name, filename)
                
                # Get full original path (adjust this based on your actual structure)
                full_image_path = get_full_image_path(filename)
                
                # Determine prediction status based on folder name
                if folder_name == 'measurable':
                    prediction_status = 'measurable'
                else:  # not_measurable
                    prediction_status = 'not_measurable'
                
                # Add to data collection
                all_data.append({
                    'Pole_ID': pole_id,
                    'Image_Name': filename,
                    'Full_Image_Path': full_image_path,
                    'Prediction_Folder_Path': relative_path,
                    'Status': 'model_prediction',
                    'Prediction_Result': prediction_status
                })
                
            except Exception as e:
                print(f" Error processing {filename}: {e}")
                continue
    
    return all_data

def create_excel_report(data):
    """
    Create Excel file with the collected data
    """
    if not data:
        print(" No data to export!")
        return
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Reorder columns for better readability
    column_order = ['Pole_ID', 'Image_Name', 'Full_Image_Path', 'Prediction_Folder_Path', 'Status', 'Prediction_Result']
    df = df[column_order]
    
    # Save to Excel
    try:
        with pd.ExcelWriter(OUTPUT_EXCEL, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name='Prediction_Results', index=False)
            
            # Get the workbook and worksheet
            workbook = writer.book
            worksheet = writer.sheets['Prediction_Results']
            
            # Auto-adjust column widths
            for column in worksheet.columns:
                max_length = 0
                column_letter = column[0].column_letter
                for cell in column:
                    try:
                        if len(str(cell.value)) > max_length:
                            max_length = len(str(cell.value))
                    except:
                        pass
                adjusted_width = min(max_length + 2, 50)
                worksheet.column_dimensions[column_letter].width = adjusted_width
        
        print(f" Excel file saved: {OUTPUT_EXCEL}")
        print(f" Total records: {len(df)}")
        
        # Show some statistics
        measurable_count = len(df[df['Prediction_Result'] == 'measurable'])
        not_measurable_count = len(df[df['Prediction_Result'] == 'not_measurable'])
        
        print(f" Statistics:")
        print(f"   - Measurable: {measurable_count}")
        print(f"   - Not Measurable: {not_measurable_count}")
        print(f"   - Total: {measurable_count + not_measurable_count}")
        
        if measurable_count + not_measurable_count > 0:
            measurable_percent = (measurable_count / (measurable_count + not_measurable_count)) * 100
            print(f"   - Measurable Percentage: {measurable_percent:.1f}%")
        
        # Show sample data
        print(f"\n Sample data (first 5 rows):")
        print(df.head().to_string(index=False))
        
    except Exception as e:
        print(f" Error saving Excel file: {e}")

def main():
    """
    Main function to process predictions and generate Excel report
    """
    print(" Generating Excel Report from Predictions")
    print("=" * 60)
    
    # Check if predictions folder exists
    if not os.path.exists(PREDICTIONS_BASE):
        print(f" Predictions base folder not found: {PREDICTIONS_BASE}")
        return
    
    # Process all predictions
    data = process_predictions()
    
    if data:
        # Create Excel report
        create_excel_report(data)
    else:
        print(" No data found to process!")
    
    print("\n" + "=" * 60)
    print(" Excel Report Generation Complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()