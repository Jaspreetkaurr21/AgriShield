import os
import shutil

# ==========================================
# 1. SETUP YOUR PATHS
# ==========================================
# Change this to wherever you unzipped the downloaded IP102 dataset
SOURCE_DIR = r"E:\downloads\pest_image_dataset" 

# This is where the script will save your newly filtered dataset
DEST_DIR = os.path.join(os.getcwd(), "filtered_pest_images") 

# ==========================================
# 2. MAPPING DICTIONARY
# ==========================================
# Keys = The folder name or keyword in the IP102 dataset
# Values = The exact name used in your ML app (pest_dataset.csv)
PEST_MAPPING = {
    "aphid": "Aphids",
    "army_worm": "Armyworm", 
    "fall_armyworm": "Fall Armyworm",
    "brown_plant_hopper": "Brown Planthopper",
    "stem_borer": "Stem Borer",
    "pink_bollworm": "Pink Bollworm",
    "whitefly": "Whitefly",
    "shoot_borer": "Early Shoot Borer",
    "top_borer": "Top Borer"
}

def extract_relevant_pests():
    print("🌱 Starting dataset extraction...\n")
    
    # Create the destination folder if it doesn't exist
    os.makedirs(DEST_DIR, exist_ok=True)
    
    found_classes = 0
    copied_images = 0

    # Look through every folder in the downloaded IP102 dataset
    for folder_name in os.listdir(SOURCE_DIR):
        folder_path = os.path.join(SOURCE_DIR, folder_name)
        
        if os.path.isdir(folder_path):
            # Check if this IP102 folder matches any of our target pests
            for keyword, exact_name in PEST_MAPPING.items():
                
                # If we find a match (ignoring upper/lower case)
                if keyword.lower() in folder_name.lower():
                    
                    # Create a folder in our new dataset with the EXACT ML name
                    target_folder = os.path.join(DEST_DIR, exact_name)
                    os.makedirs(target_folder, exist_ok=True)
                    
                    print(f"✅ Found match: '{folder_name}' -> copying to '{exact_name}'")
                    found_classes += 1
                    
                    # Copy all images from the IP102 folder to our new folder
                    for image_file in os.listdir(folder_path):
                        if image_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                            src_image = os.path.join(folder_path, image_file)
                            dst_image = os.path.join(target_folder, image_file)
                            
                            shutil.copy2(src_image, dst_image)
                            copied_images += 1
                            
                    break # Move to the next folder in IP102

    print(f"\n🎉 Extraction Complete!")
    print(f"Copied {copied_images} images across {found_classes} pest categories into: {DEST_DIR}")

if __name__ == "__main__":
    extract_relevant_pests()