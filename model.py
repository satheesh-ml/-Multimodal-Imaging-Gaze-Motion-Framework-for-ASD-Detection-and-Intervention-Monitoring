
import os
import re
import json
import gc
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict
from PIL import Image
from tqdm import tqdm

# ============================================================
# STEP 1: PROJECT ROOT AND DATASET PATHS
# ============================================================
try:
    PROJECT_ROOT=Path(__file__).resolve().parent
except NameError:
    PROJECT_ROOT=Path.cwd()
ABIDE_ROOT=PROJECT_ROOT/"dataset"/"ABIDE_I"
CPAC_FOLDER=ABIDE_ROOT/"cpac_filt_global"
PHENOTYPIC_FOLDER=ABIDE_ROOT/"phenotypic"
STRUCTURAL_FOLDER=ABIDE_ROOT/"structural_T1w"

# ============================================================
# STEP 2: SALIENCY4ASD PATH
# ============================================================
SALIENCY_CANDIDATES=[
    PROJECT_ROOT/"TrainingDataset (1)"/"TrainingData",
    PROJECT_ROOT/"TrainingDataset"/"TrainingData",
    PROJECT_ROOT/"Saliency4ASD"/"TrainingDataset (1)"/"TrainingData",
    PROJECT_ROOT/"Saliency4ASD"/"TrainingDataset"/"TrainingData",
    PROJECT_ROOT/"dataset"/"Saliency4ASD"/"TrainingDataset"/"TrainingData"
]
SALIENCY_FOLDER=next((p for p in SALIENCY_CANDIDATES if p.exists()),None)
if SALIENCY_FOLDER is None:
    for p in PROJECT_ROOT.rglob("TrainingData"):
        if p.is_dir() and p.parent.name.startswith("TrainingDataset"):
            SALIENCY_FOLDER=p
            break

# ============================================================
# STEP 3: MMASD OPTICAL FLOW PATH
# ============================================================
OPTICAL_FLOW_CANDIDATES=[
    PROJECT_ROOT/"optical_flow_jpg",
    PROJECT_ROOT/"dataset"/"optical_flow_jpg",
    PROJECT_ROOT/"MMASD"/"optical_flow_jpg",
    PROJECT_ROOT/"dataset"/"MMASD"/"optical_flow_jpg"
]
OPTICAL_FLOW_FOLDER=next((p for p in OPTICAL_FLOW_CANDIDATES if p.exists()),None)
if OPTICAL_FLOW_FOLDER is None:
    for p in PROJECT_ROOT.rglob("optical_flow_jpg"):
        if p.is_dir():
            OPTICAL_FLOW_FOLDER=p
            break

# ============================================================
# STEP 4: MMASD 2D OPENPOSE PATH
# ============================================================
OPENPOSE_CANDIDATES=[
    PROJECT_ROOT/"2D_openpose"/"output",
    PROJECT_ROOT/"dataset"/"2D_openpose"/"output",
    PROJECT_ROOT/"MMASD"/"2D_openpose"/"output",
    PROJECT_ROOT/"dataset"/"MMASD"/"2D_openpose"/"output"
]
OPENPOSE_FOLDER=next((p for p in OPENPOSE_CANDIDATES if p.exists()),None)
if OPENPOSE_FOLDER is None:
    for p in PROJECT_ROOT.rglob("output"):
        if p.is_dir() and p.parent.name.lower()=="2d_openpose":
            OPENPOSE_FOLDER=p
            break

# ============================================================
# STEP 5: MMASD ROMP 3D COORDINATES PATH
# ============================================================
ROMP_CANDIDATES=[
    PROJECT_ROOT/"ROMP_3D_Coordinates",
    PROJECT_ROOT/"dataset"/"ROMP_3D_Coordinates",
    PROJECT_ROOT/"MMASD"/"ROMP_3D_Coordinates",
    PROJECT_ROOT/"dataset"/"MMASD"/"ROMP_3D_Coordinates"
]
ROMP_FOLDER=next((p for p in ROMP_CANDIDATES if p.exists()),None)
if ROMP_FOLDER is None:
    for p in PROJECT_ROOT.rglob("ROMP_3D_Coordinates"):
        if p.is_dir():
            ROMP_FOLDER=p
            break

# ============================================================
# STEP 6: VALIDATE DATASET PATHS
# ============================================================
print("\n"+"="*85)
print("MULTIMODAL ASD DATASET LOADING")
print("="*85)
print("PROJECT ROOT:",PROJECT_ROOT)
print("ABIDE I:",ABIDE_ROOT)
print("SALIENCY4ASD:",SALIENCY_FOLDER)
print("MMASD OPTICAL FLOW:",OPTICAL_FLOW_FOLDER)
print("MMASD 2D OPENPOSE:",OPENPOSE_FOLDER)
print("MMASD ROMP 3D:",ROMP_FOLDER)
if not ABIDE_ROOT.exists():
    raise FileNotFoundError(f"ABIDE I folder not found: {ABIDE_ROOT.resolve()}")
if SALIENCY_FOLDER is None:
    raise FileNotFoundError("Saliency4ASD TrainingData folder not found. Set SALIENCY_FOLDER manually.")
if OPTICAL_FLOW_FOLDER is None:
    raise FileNotFoundError("optical_flow_jpg folder not found. Set OPTICAL_FLOW_FOLDER manually.")
if OPENPOSE_FOLDER is None:
    raise FileNotFoundError("2D_openpose/output folder not found. Set OPENPOSE_FOLDER manually.")
if ROMP_FOLDER is None:
    raise FileNotFoundError("ROMP_3D_Coordinates folder not found. Set ROMP_FOLDER manually.")

# ============================================================
# STEP 7: COMMON FUNCTIONS
# ============================================================
IMAGE_EXTENSIONS={".jpg",".jpeg",".png",".bmp",".tif",".tiff"}
TEXT_EXTENSIONS={".txt",".csv",".tsv",".dat",".asc",".log"}
def find_images(folder):
    if not folder.exists():
        return []
    return sorted([p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS])
def find_texts(folder):
    if not folder.exists():
        return []
    return sorted([p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in TEXT_EXTENSIONS])
def extract_participant_id(path):
    path=str(path)
    match=re.search(r"(sub[-_]\d+)",path,re.IGNORECASE)
    if match:
        return match.group(1)
    match=re.search(r"(?<!\d)(\d{5})(?!\d)",path)
    if match:
        return match.group(1)
    return Path(path).stem.split("_")[0]
def load_image(path,grayscale=False):
    with Image.open(path) as img:
        img=img.convert("L" if grayscale else "RGB")
        return np.asarray(img,dtype=np.float32)

# ============================================================
# STEP 8: ABIDE I PHENOTYPIC CSV LOADING
# ============================================================
print("\n"+"="*85)
print("STEP 8: ABIDE I PHENOTYPIC DATA")
print("="*85)
phenotypic_data={}
if PHENOTYPIC_FOLDER.exists():
    phenotypic_files=sorted(PHENOTYPIC_FOLDER.rglob("*.csv"))
    for file in phenotypic_files:
        try:
            data=pd.read_csv(file,low_memory=False)
            phenotypic_data[file.stem]=data
            print("\nFile:",file.name)
            print("Shape:",data.shape)
            print("Columns:",list(data.columns))
        except Exception as e:
            print("CSV Error:",file.name,e)
else:
    print("Phenotypic folder not found.")
print("Total Phenotypic CSV Files:",len(phenotypic_data))

# ============================================================
# STEP 9: ABIDE I CPAC FUNCTIONAL MRI
# ============================================================
print("\n"+"="*85)
print("STEP 9: ABIDE I CPAC FUNCTIONAL MRI")
print("="*85)
cpac_files=[]
if CPAC_FOLDER.exists():
    cpac_files=sorted(set(list(CPAC_FOLDER.rglob("*.nii.gz"))+list(CPAC_FOLDER.rglob("*.nii"))))
cpac_groups=defaultdict(list)
for file in cpac_files:
    relative=file.relative_to(CPAC_FOLDER)
    modality=relative.parts[0] if len(relative.parts)>1 else "Uncategorized"
    cpac_groups[modality].append(file)
print("Total CPAC NIfTI Files:",len(cpac_files))
for name,files in sorted(cpac_groups.items()):
    print(f"{name:<25}: {len(files)}")

# ============================================================
# STEP 10: ABIDE I STRUCTURAL T1W MRI
# ============================================================
print("\n"+"="*85)
print("STEP 10: ABIDE I STRUCTURAL T1W MRI")
print("="*85)
structural_files=[]
if STRUCTURAL_FOLDER.exists():
    structural_files=sorted(set(list(STRUCTURAL_FOLDER.rglob("*.nii.gz"))+list(STRUCTURAL_FOLDER.rglob("*.nii"))))
site_groups=defaultdict(list)
for file in structural_files:
    relative=file.relative_to(STRUCTURAL_FOLDER)
    site=relative.parts[0] if len(relative.parts)>1 else "Unknown"
    site_groups[site].append(file)
print("Total Structural NIfTI Files:",len(structural_files))
for name,files in sorted(site_groups.items()):
    print(f"{name:<20}: {len(files)}")

# ============================================================
# STEP 11: ABIDE I NIFTI METADATA
# ============================================================
print("\n"+"="*85)
print("STEP 11: ABIDE I NIFTI METADATA")
print("="*85)
all_nifti_files=sorted(set(cpac_files+structural_files))
nifti_records=[]
for file in tqdm(all_nifti_files,desc="ABIDE NIfTI"):
    try:
        nii=nib.load(str(file))
        shape=nii.shape
        zooms=nii.header.get_zooms()
        relative=file.relative_to(ABIDE_ROOT)
        main_folder=relative.parts[0]
        if main_folder=="cpac_filt_global":
            modality=relative.parts[1] if len(relative.parts)>1 else "Uncategorized"
            site="Not Applicable"
        else:
            modality="Structural_T1w"
            site=relative.parts[1] if len(relative.parts)>1 else "Unknown"
        nifti_records.append({
            "Participant_ID":extract_participant_id(file),
            "Main_Folder":main_folder,
            "Modality":modality,
            "Site":site,
            "File_Name":file.name,
            "Dimensions":str(shape),
            "Number_of_Dimensions":len(shape),
            "X_Dimension":shape[0],
            "Y_Dimension":shape[1],
            "Z_Dimension":shape[2],
            "T_Dimension":shape[3] if len(shape)==4 else 1,
            "Voxel_Size":str(zooms),
            "Data_Type":str(nii.header.get_data_dtype()),
            "File_Size_MB":round(file.stat().st_size/(1024*1024),3),
            "File_Path":str(file),
            "Status":"Successfully Read"
        })
    except Exception as e:
        nifti_records.append({"File_Name":file.name,"File_Path":str(file),"Status":str(e)})
nifti_df=pd.DataFrame(nifti_records)
successful_nifti=nifti_df[nifti_df["Status"]=="Successfully Read"].copy()
print("Total NIfTI Files:",len(all_nifti_files))
print("Successfully Read:",len(successful_nifti))
print("Failed:",len(nifti_df)-len(successful_nifti))

# ============================================================
# STEP 12: ABIDE I MRI SAMPLE LOADING
# ============================================================
print("\n"+"="*85)
print("STEP 12: ABIDE I MRI SAMPLE LOADING")
print("="*85)
def load_nifti_sample(path):
    nii=nib.load(str(path))
    if len(nii.shape)==3:
        return np.asarray(nii.dataobj,dtype=np.float32)
    if len(nii.shape)==4:
        return np.asarray(nii.dataobj[:,:,:,nii.shape[3]//2],dtype=np.float32)
    raise ValueError(f"Unsupported NIfTI dimensions: {nii.shape}")
sample_files={}
for name,files in cpac_groups.items():
    if files:
        sample_files["CPAC_"+name]=files[0]
for name,files in site_groups.items():
    if files:
        sample_files["Structural_"+name]=files[0]
sample_mri={}
for name,file in sample_files.items():
    try:
        volume=load_nifti_sample(file)
        sample_mri[name]=volume
        print("\nModality:",name)
        print("File:",file.name)
        print("Shape:",volume.shape)
        print("Minimum:",np.nanmin(volume))
        print("Maximum:",np.nanmax(volume))
    except Exception as e:
        print("MRI Error:",name,e)

# ============================================================
# STEP 13: ABIDE I MRI VISUALIZATION
# ============================================================
print("\n"+"="*85)
print("STEP 13: ABIDE I MRI VISUALIZATION")
print("="*85)
for name,volume in sample_mri.items():
    x,y,z=volume.shape
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    fig.suptitle("ABIDE I - "+name,fontsize=16,fontweight="bold")
    axes[0].imshow(volume[x//2,:,:].T,cmap="gray",origin="lower")
    axes[0].set_title("Sagittal")
    axes[1].imshow(volume[:,y//2,:].T,cmap="gray",origin="lower")
    axes[1].set_title("Coronal")
    axes[2].imshow(volume[:,:,z//2].T,cmap="gray",origin="lower")
    axes[2].set_title("Axial")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.show()
    plt.close()

# ============================================================
# STEP 14: SALIENCY4ASD FOLDER CONFIGURATION
# ============================================================
print("\n"+"="*85)
print("STEP 14: SALIENCY4ASD DATASET")
print("="*85)
SALIENCY_TEXT_FOLDERS={
    "ASD":SALIENCY_FOLDER/"ASD",
    "TD":SALIENCY_FOLDER/"TD"
}
SALIENCY_IMAGE_FOLDERS={
    "ASD_FixMaps":SALIENCY_FOLDER/"ASD_FixMaps",
    "Images":SALIENCY_FOLDER/"Images",
    "TD_FixMaps":SALIENCY_FOLDER/"TD_FixMaps"
}
for name,folder in {**SALIENCY_TEXT_FOLDERS,**SALIENCY_IMAGE_FOLDERS}.items():
    print(name,":","AVAILABLE" if folder.exists() else "NOT FOUND")

# ============================================================
# STEP 15: SALIENCY4ASD TEXT LOADING
# ============================================================
print("\n"+"="*85)
print("STEP 15: SALIENCY4ASD GAZE TEXT DATA")
print("="*85)
saliency_text_data={}
for class_name,folder in SALIENCY_TEXT_FOLDERS.items():
    files=find_texts(folder)
    print("\n",class_name,"Text Files:",len(files))
    for file in tqdm(files,desc=class_name):
        try:
            content=file.read_text(encoding="utf-8",errors="replace")
            saliency_text_data[str(file)]={
                "Participant_ID":extract_participant_id(file),
                "Class":class_name,
                "File_Name":file.name,
                "Content":content
            }
        except Exception as e:
            print("Text Error:",file.name,e)
print("Total Saliency Text Files:",len(saliency_text_data))

# ============================================================
# STEP 16: SALIENCY4ASD IMAGE LOADING
# ============================================================
print("\n"+"="*85)
print("STEP 16: SALIENCY4ASD IMAGE LOADING")
print("="*85)
saliency_images={}
saliency_samples={}
saliency_image_records=[]
for name,folder in SALIENCY_IMAGE_FOLDERS.items():
    files=find_images(folder)
    saliency_images[name]=files
    print(f"{name:<20}: {len(files)} images")
    for file in tqdm(files,desc=name):
        try:
            with Image.open(file) as img:
                width,height=img.size
                mode=img.mode
                img.verify()
            saliency_image_records.append({
                "File_Name":file.name,
                "Folder":name,
                "Width":width,
                "Height":height,
                "Mode":mode,
                "File_Path":str(file),
                "Status":"Successfully Read"
            })
        except Exception as e:
            saliency_image_records.append({"File_Name":file.name,"Folder":name,"Status":str(e)})
    if files:
        try:
            saliency_samples[name]=load_image(files[0],"FixMaps" in name)
            print("Sample:",files[0].name)
            print("Shape:",saliency_samples[name].shape)
        except Exception as e:
            print("Sample Error:",name,e)
saliency_image_df=pd.DataFrame(saliency_image_records)

# ============================================================
# STEP 17: SALIENCY4ASD IMAGE VISUALIZATION
# ============================================================
print("\n"+"="*85)
print("STEP 17: SALIENCY4ASD VISUALIZATION")
print("="*85)
for name,arr in saliency_samples.items():
    plt.figure(figsize=(8,6))
    if "FixMaps" in name:
        plt.imshow(arr,cmap="hot")
    else:
        plt.imshow(np.clip(arr,0,255).astype(np.uint8))
    plt.title("Saliency4ASD - "+name,fontsize=16,fontweight="bold")
    plt.axis("off")
    plt.tight_layout()
    plt.show()
    plt.close()

# ============================================================
# STEP 18: MMASD OPTICAL FLOW ACTIVITY DETECTION
# ============================================================
print("\n"+"="*85)
print("STEP 18: MMASD OPTICAL FLOW")
print("="*85)
activity_folders=sorted([p for p in OPTICAL_FLOW_FOLDER.iterdir() if p.is_dir()])
print("Optical Flow Main Folder:",OPTICAL_FLOW_FOLDER)
print("Total Activity Categories:",len(activity_folders))
for activity in activity_folders:
    sequences=sorted([p for p in activity.iterdir() if p.is_dir()])
    print("\nActivity:",activity.name)
    print("Sequence Folders:",len(sequences))

# ============================================================
# STEP 19: MMASD OPTICAL FLOW X/Y PAIRING
# ============================================================
print("\n"+"="*85)
print("STEP 19: MMASD OPTICAL FLOW X/Y PAIRING")
print("="*85)
mmasd_sequence_records=[]
mmasd_frame_records=[]
mmasd_sample_pairs={}
activity_frame_counts=defaultdict(int)
for activity in activity_folders:
    sequences=sorted([p for p in activity.iterdir() if p.is_dir()])
    for sequence in tqdm(sequences,desc=activity.name):
        files=find_images(sequence)
        x_images={}
        y_images={}
        for file in files:
            match=re.fullmatch(r"(.+)_([xy])",file.stem,re.IGNORECASE)
            if match:
                frame_id=match.group(1)
                if match.group(2).lower()=="x":
                    x_images[frame_id]=file
                else:
                    y_images[frame_id]=file
        paired_ids=sorted(set(x_images)&set(y_images))
        activity_frame_counts[activity.name]+=len(paired_ids)
        mmasd_sequence_records.append({
            "Activity":activity.name,
            "Sequence":sequence.name,
            "Participant_ID":extract_participant_id(sequence),
            "Total_Images":len(files),
            "X_Images":len(x_images),
            "Y_Images":len(y_images),
            "Paired_Frames":len(paired_ids),
            "Missing_Y":len(set(x_images)-set(y_images)),
            "Missing_X":len(set(y_images)-set(x_images))
        })
        for frame_id in paired_ids:
            x_path=x_images[frame_id]
            y_path=y_images[frame_id]
            try:
                with Image.open(x_path) as img:
                    x_width,x_height=img.size
                    img.verify()
                with Image.open(y_path) as img:
                    y_width,y_height=img.size
                    img.verify()
                same_size=(x_width==y_width and x_height==y_height)
                mmasd_frame_records.append({
                    "Activity":activity.name,
                    "Sequence":sequence.name,
                    "Participant_ID":extract_participant_id(sequence),
                    "Frame_ID":frame_id,
                    "X_File":x_path.name,
                    "Y_File":y_path.name,
                    "X_Width":x_width,
                    "X_Height":x_height,
                    "Y_Width":y_width,
                    "Y_Height":y_height,
                    "Same_Dimensions":same_size,
                    "Status":"Successfully Read" if same_size else "Dimension Mismatch"
                })
                if activity.name not in mmasd_sample_pairs:
                    mmasd_sample_pairs[activity.name]=(x_path,y_path)
            except Exception as e:
                mmasd_frame_records.append({
                    "Activity":activity.name,
                    "Sequence":sequence.name,
                    "Frame_ID":frame_id,
                    "Status":str(e)
                })
mmasd_sequence_df=pd.DataFrame(mmasd_sequence_records)
mmasd_frame_df=pd.DataFrame(mmasd_frame_records)
print("Total Sequences:",len(mmasd_sequence_df))
print("Total Paired Frames:",len(mmasd_frame_df))
for name,count in sorted(activity_frame_counts.items()):
    print(f"{name:<25}: {count} paired frames")

# ============================================================
# STEP 20: MMASD OPTICAL FLOW SAMPLE LOADING
# ============================================================
print("\n"+"="*85)
print("STEP 20: MMASD OPTICAL FLOW SAMPLE LOADING")
print("="*85)
mmasd_samples={}
for activity,(x_path,y_path) in mmasd_sample_pairs.items():
    try:
        x_image=load_image(x_path,True)
        y_image=load_image(y_path,True)
        mmasd_samples[activity]={
            "X":x_image,
            "Y":y_image,
            "X_Path":x_path,
            "Y_Path":y_path
        }
        print("\nActivity:",activity)
        print("X Image:",x_path.name,"Shape:",x_image.shape)
        print("Y Image:",y_path.name,"Shape:",y_image.shape)
    except Exception as e:
        print("Optical Flow Error:",activity,e)

# ============================================================
# STEP 21: MMASD OPTICAL FLOW VISUALIZATION
# ============================================================
print("\n"+"="*85)
print("STEP 21: MMASD OPTICAL FLOW VISUALIZATION")
print("="*85)
for activity,data in mmasd_samples.items():
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    fig.suptitle("MMASD - "+activity,fontsize=16,fontweight="bold")
    axes[0].imshow(data["X"],cmap="gray")
    axes[0].set_title("Optical Flow X Component")
    axes[1].imshow(data["Y"],cmap="gray")
    axes[1].set_title("Optical Flow Y Component")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.show()
    plt.close()

# ============================================================
# STEP 22: MMASD 2D OPENPOSE ACTIVITY DETECTION
# ============================================================
print("\n"+"="*85)
print("STEP 22: MMASD 2D OPENPOSE")
print("="*85)
openpose_activity_folders=sorted([p for p in OPENPOSE_FOLDER.iterdir() if p.is_dir()])
print("OpenPose Main Folder:",OPENPOSE_FOLDER)
print("Total OpenPose Activities:",len(openpose_activity_folders))
for activity in openpose_activity_folders:
    sequences=sorted([p for p in activity.iterdir() if p.is_dir()])
    json_files=list(activity.rglob("*_keypoints.json"))
    print("\nActivity:",activity.name)
    print("Sequence Folders:",len(sequences))
    print("JSON Keypoint Files:",len(json_files))

# ============================================================
# STEP 23: OPENPOSE JSON KEYPOINT LOADING
# ============================================================
print("\n"+"="*85)
print("STEP 23: OPENPOSE JSON KEYPOINT LOADING")
print("="*85)
openpose_sequence_records=[]
openpose_frame_records=[]
openpose_sample_data={}
openpose_activity_counts=defaultdict(int)
def parse_keypoint_array(person,key):
    values=person.get(key,[])
    if not isinstance(values,list) or len(values)==0:
        return np.empty((0,3),dtype=np.float32)
    try:
        array=np.asarray(values,dtype=np.float32)
        if array.size%3!=0:
            return array
        return array.reshape(-1,3)
    except (ValueError,TypeError):
        return np.empty((0,3),dtype=np.float32)
def load_openpose_json(json_path):
    with open(json_path,"r",encoding="utf-8") as f:
        content=json.load(f)
    people=content.get("people",[])
    parsed_people=[]
    for person_index,person in enumerate(people):
        parsed_people.append({
            "Person_Index":person_index,
            "Body_Keypoints":parse_keypoint_array(person,"pose_keypoints_2d"),
            "Face_Keypoints":parse_keypoint_array(person,"face_keypoints_2d"),
            "Left_Hand_Keypoints":parse_keypoint_array(person,"hand_left_keypoints_2d"),
            "Right_Hand_Keypoints":parse_keypoint_array(person,"hand_right_keypoints_2d")
        })
    return {
        "Version":content.get("version"),
        "People_Count":len(people),
        "People":parsed_people
    }
for activity in openpose_activity_folders:
    sequences=sorted([p for p in activity.iterdir() if p.is_dir()])
    for sequence in tqdm(sequences,desc="OpenPose "+activity.name):
        json_files=sorted(sequence.glob("*_keypoints.json"))
        sequence_body_frames=0
        sequence_face_frames=0
        sequence_hand_frames=0
        loaded_frames=0
        for json_file in json_files:
            try:
                frame_data=load_openpose_json(json_file)
                people=frame_data["People"]
                body_count=sum(len(p["Body_Keypoints"]) for p in people)
                face_count=sum(len(p["Face_Keypoints"]) for p in people)
                left_count=sum(len(p["Left_Hand_Keypoints"]) for p in people)
                right_count=sum(len(p["Right_Hand_Keypoints"]) for p in people)
                hand_count=left_count+right_count
                sequence_body_frames+=body_count
                sequence_face_frames+=face_count
                sequence_hand_frames+=hand_count
                loaded_frames+=1
                openpose_activity_counts[activity.name]+=1
                openpose_frame_records.append({
                    "Activity":activity.name,
                    "Sequence":sequence.name,
                    "Participant_ID":extract_participant_id(sequence),
                    "Frame_ID":json_file.stem,
                    "File_Name":json_file.name,
                    "People_Count":frame_data["People_Count"],
                    "Body_Keypoints":body_count,
                    "Face_Keypoints":face_count,
                    "Left_Hand_Keypoints":left_count,
                    "Right_Hand_Keypoints":right_count,
                    "Status":"Successfully Read"
                })
                if activity.name not in openpose_sample_data and people:
                    openpose_sample_data[activity.name]={
                        "Activity":activity.name,
                        "Sequence":sequence.name,
                        "File":json_file,
                        "Data":frame_data
                    }
            except Exception as e:
                openpose_frame_records.append({
                    "Activity":activity.name,
                    "Sequence":sequence.name,
                    "File_Name":json_file.name,
                    "Status":"Error: "+str(e)
                })
        openpose_sequence_records.append({
            "Activity":activity.name,
            "Sequence":sequence.name,
            "Participant_ID":extract_participant_id(sequence),
            "Total_JSON_Files":len(json_files),
            "Successfully_Loaded_Frames":loaded_frames,
            "Body_Keypoint_Count":sequence_body_frames,
            "Face_Keypoint_Count":sequence_face_frames,
            "Hand_Keypoint_Count":sequence_hand_frames
        })
openpose_sequence_df=pd.DataFrame(openpose_sequence_records)
openpose_frame_df=pd.DataFrame(openpose_frame_records)
print("\nTotal OpenPose Sequences:",len(openpose_sequence_df))
print("Total OpenPose JSON Frames:",len(openpose_frame_df))
if not openpose_frame_df.empty:
    print("\nOpenPose Frame Status:")
    print(openpose_frame_df["Status"].value_counts().to_string())

# ============================================================
# STEP 24: OPENPOSE KEYPOINT SAMPLE SUMMARY
# ============================================================
print("\n"+"="*85)
print("STEP 24: OPENPOSE KEYPOINT SAMPLE SUMMARY")
print("="*85)
for activity,sample in openpose_sample_data.items():
    print("\nActivity:",activity)
    print("Sequence:",sample["Sequence"])
    print("JSON File:",sample["File"].name)
    frame=sample["Data"]
    print("People Detected:",frame["People_Count"])
    for person in frame["People"]:
        print("\nPerson:",person["Person_Index"])
        print("Body Keypoints:",person["Body_Keypoints"].shape)
        print("Face Keypoints:",person["Face_Keypoints"].shape)
        print("Left Hand Keypoints:",person["Left_Hand_Keypoints"].shape)
        print("Right Hand Keypoints:",person["Right_Hand_Keypoints"].shape)

# ============================================================
# STEP 25: OPENPOSE BODY KEYPOINT VISUALIZATION
# ============================================================
print("\n"+"="*85)
print("STEP 25: OPENPOSE BODY KEYPOINT VISUALIZATION")
print("="*85)
for activity,sample in openpose_sample_data.items():
    people=sample["Data"]["People"]
    if not people:
        continue
    body=people[0]["Body_Keypoints"]
    if body.size==0:
        print("No body keypoints available:",activity)
        continue
    valid=body[:,2]>0
    body_valid=body[valid]
    if len(body_valid)==0:
        print("No confident body points:",activity)
        continue
    plt.figure(figsize=(8,6))
    plt.scatter(body_valid[:,0],body_valid[:,1],s=25)
    for index,(x,y,confidence) in enumerate(body):
        if confidence>0:
            plt.text(x,y,str(index),fontsize=8)
    plt.gca().invert_yaxis()
    plt.title("2D OpenPose Body Keypoints - "+activity,fontsize=14,fontweight="bold")
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    plt.close()

# ============================================================
# STEP 26: MMASD ROMP 3D ACTIVITY DETECTION
# ============================================================
print("\n"+"="*85)
print("STEP 26: MMASD ROMP 3D COORDINATES")
print("="*85)
romp_activity_folders=sorted([p for p in ROMP_FOLDER.iterdir() if p.is_dir()])
print("ROMP Main Folder:",ROMP_FOLDER)
print("Total ROMP Activity Categories:",len(romp_activity_folders))
for activity in romp_activity_folders:
    sequences=sorted([p for p in activity.iterdir() if p.is_dir()])
    npz_files=list(activity.rglob("*.npz"))
    print("\nActivity:",activity.name)
    print("Sequence Folders:",len(sequences))
    print("NPZ Files:",len(npz_files))

# ============================================================
# STEP 27: ROMP 3D NPZ FILE LOADING
# ============================================================
print("\n"+"="*85)
print("STEP 27: ROMP 3D NPZ LOADING")
print("="*85)
romp_sequence_records=[]
romp_frame_records=[]
romp_sample_data={}
romp_activity_counts=defaultdict(int)
def load_romp_npz(npz_path):
    with np.load(npz_path,allow_pickle=False) as data:
        result={}
        for key in data.files:
            array=data[key]
            result[key]={
                "Array":array,
                "Shape":array.shape,
                "Data_Type":str(array.dtype),
                "Size":array.size
            }
        return result
for activity in romp_activity_folders:
    sequences=sorted([p for p in activity.iterdir() if p.is_dir()])
    for sequence in tqdm(sequences,desc="ROMP "+activity.name):
        npz_files=sorted(sequence.glob("*.npz"))
        loaded_frames=0
        for npz_file in npz_files:
            try:
                frame_data=load_romp_npz(npz_file)
                loaded_frames+=1
                romp_activity_counts[activity.name]+=1
                array_shapes={key:str(value["Shape"]) for key,value in frame_data.items()}
                array_types={key:value["Data_Type"] for key,value in frame_data.items()}
                romp_frame_records.append({
                    "Activity":activity.name,
                    "Sequence":sequence.name,
                    "Participant_ID":extract_participant_id(sequence),
                    "Frame_ID":npz_file.stem,
                    "File_Name":npz_file.name,
                    "Array_Count":len(frame_data),
                    "Array_Names":", ".join(frame_data.keys()),
                    "Array_Shapes":str(array_shapes),
                    "Array_Data_Types":str(array_types),
                    "Status":"Successfully Read"
                })
                if activity.name not in romp_sample_data:
                    romp_sample_data[activity.name]={
                        "Activity":activity.name,
                        "Sequence":sequence.name,
                        "File":npz_file,
                        "Data":frame_data
                    }
            except Exception as e:
                romp_frame_records.append({
                    "Activity":activity.name,
                    "Sequence":sequence.name,
                    "Participant_ID":extract_participant_id(sequence),
                    "Frame_ID":npz_file.stem,
                    "File_Name":npz_file.name,
                    "Status":"Error: "+str(e)
                })
        romp_sequence_records.append({
            "Activity":activity.name,
            "Sequence":sequence.name,
            "Participant_ID":extract_participant_id(sequence),
            "Total_NPZ_Files":len(npz_files),
            "Successfully_Loaded_Frames":loaded_frames
        })
romp_sequence_df=pd.DataFrame(romp_sequence_records)
romp_frame_df=pd.DataFrame(romp_frame_records)
print("\nTotal ROMP Sequences:",len(romp_sequence_df))
print("Total ROMP NPZ Frames:",len(romp_frame_df))
if not romp_frame_df.empty:
    print("\nROMP Frame Status:")
    print(romp_frame_df["Status"].value_counts().to_string())

# ============================================================
# STEP 28: ROMP 3D ARRAY DETAILS
# ============================================================
print("\n"+"="*85)
print("STEP 28: ROMP 3D KEYPOINT ARRAY DETAILS")
print("="*85)
for activity,sample in romp_sample_data.items():
    print("\nActivity:",activity)
    print("Sequence:",sample["Sequence"])
    print("NPZ File:",sample["File"].name)
    print("Available Arrays:",list(sample["Data"].keys()))
    for key,info in sample["Data"].items():
        array=info["Array"]
        print("\nArray Name:",key)
        print("Shape:",array.shape)
        print("Data Type:",array.dtype)
        print("Number of Elements:",array.size)
        if array.size>0 and np.issubdtype(array.dtype,np.number):
            print("Minimum:",np.nanmin(array))
            print("Maximum:",np.nanmax(array))
            print("Sample Values:",array.reshape(-1)[:10])

# ============================================================
# STEP 29: ROMP 3D COORDINATE SAMPLE VISUALIZATION
# ============================================================
print("\n"+"="*85)
print("STEP 29: ROMP 3D COORDINATE VISUALIZATION")
print("="*85)
for activity,sample in romp_sample_data.items():
    numeric_arrays=[]
    for key,info in sample["Data"].items():
        array=info["Array"]
        if array.size>0 and np.issubdtype(array.dtype,np.number):
            numeric_arrays.append((key,array))
    if not numeric_arrays:
        print("No numeric arrays available:",activity)
        continue
    selected_key,selected_array=numeric_arrays[0]
    coordinates=np.asarray(selected_array)
    coordinates=np.squeeze(coordinates)
    if coordinates.ndim==1 and coordinates.size%3==0:
        coordinates=coordinates.reshape(-1,3)
    elif coordinates.ndim>2 and coordinates.shape[-1]==3:
        coordinates=coordinates.reshape(-1,3)
    elif coordinates.ndim==2 and coordinates.shape[-1]==3:
        pass
    else:
        print("\nActivity:",activity)
        print("Array:",selected_key)
        print("Shape not directly suitable for XYZ visualization:",coordinates.shape)
        continue
    valid=np.all(np.isfinite(coordinates),axis=1)
    coordinates=coordinates[valid]
    if len(coordinates)==0:
        print("No valid coordinates:",activity)
        continue
    fig=plt.figure(figsize=(9,7))
    ax=fig.add_subplot(111,projection="3d")
    ax.scatter(
        coordinates[:,0],
        coordinates[:,1],
        coordinates[:,2],
        s=25
    )
    ax.set_title("ROMP 3D Coordinates - "+activity,fontsize=14,fontweight="bold")
    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")
    ax.set_zlabel("Z Coordinate")
    plt.tight_layout()
    plt.show()
    plt.close()

# ============================================================
# STEP 30: ROMP ACTIVITY-WISE SUMMARY
# ============================================================
print("\n"+"="*85)
print("STEP 30: ROMP ACTIVITY-WISE SUMMARY")
print("="*85)
for activity,count in sorted(romp_activity_counts.items()):
    print(f"{activity:<25}: {count} NPZ frames")

# ============================================================
# STEP 31: FINAL MULTIMODAL DATASET SUMMARY
# ============================================================
print("\n"+"="*95)
print("FINAL MULTIMODAL ASD DATASET SUMMARY")
print("="*95)
print("\nDATASET 1: ABIDE I")
print("-"*75)
print("Phenotypic CSV Files:",len(phenotypic_data))
print("CPAC NIfTI Files:",len(cpac_files))
print("Structural T1w NIfTI Files:",len(structural_files))
print("Total NIfTI Files:",len(all_nifti_files))
print("Successfully Read NIfTI:",len(successful_nifti))
print("MRI Samples:",len(sample_mri))
print("\nDATASET 2: SALIENCY4ASD")
print("-"*75)
print("ASD Text Files:",len(find_texts(SALIENCY_TEXT_FOLDERS["ASD"])))
print("TD Text Files:",len(find_texts(SALIENCY_TEXT_FOLDERS["TD"])))
for name,files in saliency_images.items():
    print(f"{name:<25}: {len(files)} images")
print("Loaded Text Files:",len(saliency_text_data))
print("Image Samples:",len(saliency_samples))
print("\nDATASET 3: MMASD OPTICAL FLOW")
print("-"*75)
print("Activity Categories:",len(activity_folders))
print("Sequence Folders:",len(mmasd_sequence_df))
print("Paired Optical Flow Frames:",len(mmasd_frame_df))
print("Loaded Activity Samples:",len(mmasd_samples))
print("\nDATASET 4: MMASD 2D OPENPOSE")
print("-"*75)
print("Activity Categories:",len(openpose_activity_folders))
print("Sequence Folders:",len(openpose_sequence_df))
print("JSON Frame Records:",len(openpose_frame_df))
print("Loaded Activity Samples:",len(openpose_sample_data))
print("\nDATASET 5: MMASD ROMP 3D COORDINATES")
print("-"*75)
print("Activity Categories:",len(romp_activity_folders))
print("Sequence Folders:",len(romp_sequence_df))
print("NPZ Frame Records:",len(romp_frame_df))
print("Loaded Activity Samples:",len(romp_sample_data))
print("\n"+"="*95)
print("ALL DATASET LOADING COMPLETED")
print("ABIDE I + SALIENCY4ASD + MMASD OPTICAL FLOW + 2D OPENPOSE + ROMP 3D")
print("NO OUTPUT FILES SAVED")
print("="*95)
gc.collect()

# ============================================================
# STEP 31: ENHANCEMENT AND HARMONIZATION
# DiffIR MRI Enhancement + MMASD Motion Normalization
# ============================================================
import torch
import torch.nn.functional as F
print("\n"+"="*95)
print("STEP 31: ENHANCEMENT AND HARMONIZATION")
print("="*95)

# ============================================================
# 31.1: DIFFIR MODEL CONFIGURATION
# ============================================================
DIFFIR_CHECKPOINT=PROJECT_ROOT/"DiffIR"/"diffir_model.pt"
DIFFIR_INPUT_CHANNELS=1
DIFFIR_AVAILABLE=False
diffir_model=None
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("\nDIFFIR CONFIGURATION")
print("Device:",device)
print("Checkpoint:",DIFFIR_CHECKPOINT)
# ============================================================
# 31.2: LOAD PRETRAINED DIFFIR TORCHSCRIPT MODEL
# ============================================================
if DIFFIR_CHECKPOINT.exists():
    try:
        diffir_model=torch.jit.load(
            str(DIFFIR_CHECKPOINT),
            map_location=device
        )
        diffir_model.eval()
        DIFFIR_AVAILABLE=True
        print("DiffIR Model: Successfully Loaded")
    except Exception as e:
        print("DiffIR Model Loading Error:",e)
        print("Check that the checkpoint is a compatible TorchScript model.")
else:
    print("DiffIR Checkpoint Not Found.")
    print("MRI intensity harmonization will be used as preprocessing.")
    print("Actual DiffIR inference is not available without pretrained weights.")

# ============================================================
# 31.3: MRI INTENSITY HARMONIZATION
# ============================================================
def normalize_mri_intensity(volume):
    volume=np.asarray(volume,dtype=np.float32)
    volume=np.nan_to_num(
        volume,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )
    nonzero=volume!=0
    if not np.any(nonzero):
        return np.zeros_like(volume,dtype=np.float32)
    values=volume[nonzero]
    lower,upper=np.percentile(values,[1,99])
    if upper<=lower:
        return np.zeros_like(volume,dtype=np.float32)
    clipped=np.clip(volume,lower,upper)
    normalized=(clipped-lower)/(upper-lower)
    normalized[~nonzero]=0
    return normalized.astype(np.float32)

# ============================================================
# 31.4: DIFFIR SLICE-WISE MRI ENHANCEMENT
# ============================================================
def diffir_enhance_mri(volume):
    volume=normalize_mri_intensity(volume)
    if not DIFFIR_AVAILABLE:
        return volume,"Intensity Harmonization Only"
    enhanced_volume=np.zeros_like(volume,dtype=np.float32)
    try:
        with torch.no_grad():
            for z in range(volume.shape[2]):
                image=volume[:,:,z]
                if DIFFIR_INPUT_CHANNELS==3:
                    image_input=np.repeat(
                        image[:,:,None],
                        3,
                        axis=2
                    )
                    tensor=torch.from_numpy(
                        image_input.transpose(2,0,1).copy()
                    ).float().unsqueeze(0).to(device)
                else:
                    tensor=torch.from_numpy(
                        image.copy()
                    ).float().unsqueeze(0).unsqueeze(0).to(device)
                prediction=diffir_model(tensor)
                if isinstance(prediction,(tuple,list)):
                    prediction=prediction[0]
                elif isinstance(prediction,dict):
                    prediction=next(iter(prediction.values()))
                if not torch.is_tensor(prediction):
                    raise TypeError("DiffIR output is not a Tensor.")
                prediction=prediction.float().clamp(0,1)
                output=prediction[0]
                if output.ndim==3:
                    output=output.mean(dim=0)
                enhanced_volume[:,:,z]=output.cpu().numpy()
        return enhanced_volume,"DiffIR Enhanced"
    except Exception as e:
        print("DiffIR Inference Error:",e)
        return volume,"Intensity Harmonization Fallback"

# ============================================================
# 31.5: APPLY MRI ENHANCEMENT TO ABIDE I SAMPLES
# ============================================================
print("\nABIDE I MRI ENHANCEMENT")
print("-"*75)
enhanced_mri_samples={}
mri_enhancement_records=[]
for name,volume in sample_mri.items():
    try:
        enhanced,status=diffir_enhance_mri(volume)
        enhanced_mri_samples[name]=enhanced
        mri_enhancement_records.append({
            "Modality":name,
            "Original_Shape":str(volume.shape),
            "Enhanced_Shape":str(enhanced.shape),
            "Original_Min":float(np.min(volume)),
            "Original_Max":float(np.max(volume)),
            "Enhanced_Min":float(np.min(enhanced)),
            "Enhanced_Max":float(np.max(enhanced)),
            "Enhancement_Method":status,
            "Status":"Successfully Processed"
        })
        print("\nMRI:",name)
        print("Original Shape:",volume.shape)
        print("Enhanced Shape:",enhanced.shape)
        print("Method:",status)
        print("Enhanced Range:",np.min(enhanced),np.max(enhanced))
    except Exception as e:
        print("MRI Enhancement Error:",name,e)

# ============================================================
# 31.6: VISUALIZE ORIGINAL AND ENHANCED MRI
# ============================================================
print("\nMRI ENHANCEMENT VISUALIZATION")
for name,enhanced in enhanced_mri_samples.items():
    original=sample_mri[name]
    z=original.shape[2]//2
    fig,axes=plt.subplots(1,2,figsize=(12,6))
    fig.suptitle(
        "MRI Enhancement - "+name,
        fontsize=16,
        fontweight="bold"
    )
    axes[0].imshow(original[:,:,z].T,cmap="gray",origin="lower")
    axes[0].set_title("Original MRI")
    axes[1].imshow(enhanced[:,:,z].T,cmap="gray",origin="lower")
    axes[1].set_title("Enhanced MRI")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.show()
    plt.close()

# ============================================================
# 31.7: OPTICAL FLOW MOTION NORMALIZATION
# ============================================================
print("\nMMASD OPTICAL FLOW NORMALIZATION")
print("-"*75)
def normalize_optical_flow(flow):
    flow=np.asarray(flow,dtype=np.float32)
    flow=np.nan_to_num(
        flow,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )
    scale=np.percentile(np.abs(flow),99)
    if scale<1e-8:
        return np.zeros_like(flow,dtype=np.float32)
    normalized=flow/scale
    normalized=np.clip(normalized,-1,1)
    return normalized.astype(np.float32)

normalized_optical_flow={}
optical_flow_records=[]
for activity,data in mmasd_samples.items():
    try:
        x_normalized=normalize_optical_flow(data["X"])
        y_normalized=normalize_optical_flow(data["Y"])
        normalized_optical_flow[activity]={
            "X":x_normalized,
            "Y":y_normalized,
            "X_Path":data["X_Path"],
            "Y_Path":data["Y_Path"]
        }
        optical_flow_records.append({
            "Activity":activity,
            "X_Shape":str(x_normalized.shape),
            "Y_Shape":str(y_normalized.shape),
            "X_Min":float(np.min(x_normalized)),
            "X_Max":float(np.max(x_normalized)),
            "Y_Min":float(np.min(y_normalized)),
            "Y_Max":float(np.max(y_normalized)),
            "Status":"Successfully Normalized"
        })
        print("\nActivity:",activity)
        print("X Shape:",x_normalized.shape)
        print("Y Shape:",y_normalized.shape)
        print("X Range:",x_normalized.min(),x_normalized.max())
        print("Y Range:",y_normalized.min(),y_normalized.max())
    except Exception as e:
        print("Optical Flow Normalization Error:",activity,e)

# ============================================================
# 31.8: OPTICAL FLOW NORMALIZATION VISUALIZATION
# ============================================================
for activity,data in normalized_optical_flow.items():
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    fig.suptitle(
        "Normalized Optical Flow - "+activity,
        fontsize=16,
        fontweight="bold"
    )
    axes[0].imshow(data["X"],cmap="gray",vmin=-1,vmax=1)
    axes[0].set_title("Normalized X Component")
    axes[1].imshow(data["Y"],cmap="gray",vmin=-1,vmax=1)
    axes[1].set_title("Normalized Y Component")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.show()
    plt.close()

# ============================================================
# 31.9: 2D OPENPOSE SKELETON NORMALIZATION
# ============================================================
print("\nMMASD 2D OPENPOSE NORMALIZATION")
print("-"*75)
def normalize_skeleton_2d(keypoints):
    keypoints=np.asarray(keypoints,dtype=np.float32).copy()
    if keypoints.ndim!=2 or keypoints.shape[1]!=3:
        return keypoints
    valid=(
        np.isfinite(keypoints[:,0])&
        np.isfinite(keypoints[:,1])&
        (keypoints[:,2]>0)
    )
    if not np.any(valid):
        return keypoints
    coordinates=keypoints[valid,:2]
    root=np.mean(coordinates,axis=0)
    centered=coordinates-root
    scale=np.sqrt(np.mean(np.sum(centered**2,axis=1)))
    if scale>1e-8:
        keypoints[valid,:2]=centered/scale
    else:
        keypoints[valid,:2]=centered
    return keypoints

normalized_openpose_samples={}
openpose_normalization_records=[]
for activity,sample in openpose_sample_data.items():
    try:
        normalized_people=[]
        for person in sample["Data"]["People"]:
            normalized_person={}
            for key in [
                "Body_Keypoints",
                "Face_Keypoints",
                "Left_Hand_Keypoints",
                "Right_Hand_Keypoints"
            ]:
                normalized_person[key]=normalize_skeleton_2d(
                    person[key]
                )
            normalized_people.append(normalized_person)
        normalized_openpose_samples[activity]={
            "Activity":activity,
            "Sequence":sample["Sequence"],
            "File":sample["File"],
            "People":normalized_people
        }
        openpose_normalization_records.append({
            "Activity":activity,
            "Sequence":sample["Sequence"],
            "People_Count":len(normalized_people),
            "Status":"Successfully Normalized"
        })
        print("\nActivity:",activity)
        for index,person in enumerate(normalized_people):
            print("Person:",index)
            for key,array in person.items():
                print(key,":",array.shape)
    except Exception as e:
        print("OpenPose Normalization Error:",activity,e)

# ============================================================
# 31.10: ROMP 3D SKELETON NORMALIZATION
# ============================================================
print("\nMMASD ROMP 3D COORDINATE NORMALIZATION")
print("-"*75)
def normalize_skeleton_3d(coordinates):
    coordinates=np.asarray(coordinates,dtype=np.float32).copy()
    original_shape=coordinates.shape
    if coordinates.ndim==1:
        if coordinates.size%3!=0:
            return coordinates
        coordinates=coordinates.reshape(-1,3)
    elif coordinates.shape[-1]!=3:
        return coordinates
    else:
        coordinates=coordinates.reshape(-1,3)
    valid=np.all(np.isfinite(coordinates),axis=1)
    if not np.any(valid):
        return coordinates.reshape(original_shape)
    valid_coordinates=coordinates[valid]
    root=np.mean(valid_coordinates,axis=0)
    centered=valid_coordinates-root
    scale=np.sqrt(np.mean(np.sum(centered**2,axis=1)))
    if scale>1e-8:
        coordinates[valid]=centered/scale
    else:
        coordinates[valid]=centered
    return coordinates.reshape(original_shape)

normalized_romp_samples={}
romp_normalization_records=[]
coordinate_keywords=[
    "joint","keypoint","vertex","vert","coord",
    "landmark","skeleton","position"
]
for activity,sample in romp_sample_data.items():
    try:
        normalized_arrays={}
        for key,info in sample["Data"].items():
            array=info["Array"]
            key_lower=key.lower()
            is_coordinate=(
                array.ndim>=1 and
                array.shape[-1]==3 and
                (
                    array.ndim>=2 or
                    array.size%3==0
                ) and
                any(word in key_lower for word in coordinate_keywords)
            )
            if is_coordinate:
                normalized_arrays[key]=normalize_skeleton_3d(array)
            else:
                normalized_arrays[key]=array.copy()
        normalized_romp_samples[activity]={
            "Activity":activity,
            "Sequence":sample["Sequence"],
            "File":sample["File"],
            "Data":normalized_arrays
        }
        coordinate_count=sum(
            1 for key in normalized_arrays
            if any(word in key.lower() for word in coordinate_keywords)
        )
        romp_normalization_records.append({
            "Activity":activity,
            "Sequence":sample["Sequence"],
            "Array_Count":len(normalized_arrays),
            "Coordinate_Array_Count":coordinate_count,
            "Status":"Processed"
        })
        print("\nActivity:",activity)
        print("Sequence:",sample["Sequence"])
        for key,array in normalized_arrays.items():
            print(key,":",array.shape)
    except Exception as e:
        print("ROMP Normalization Error:",activity,e)

# ============================================================
# 31.11: NORMALIZATION QUALITY CHECK
# ============================================================
print("\n"+"="*95)
print("STEP 31: NORMALIZATION QUALITY CHECK")
print("="*95)
print("\nMRI ENHANCEMENT")
print("Original MRI Samples:",len(sample_mri))
print("Enhanced MRI Samples:",len(enhanced_mri_samples))
print("\nOPTICAL FLOW")
print("Original Activity Samples:",len(mmasd_samples))
print("Normalized Activity Samples:",len(normalized_optical_flow))
print("\n2D OPENPOSE")
print("Original Activity Samples:",len(openpose_sample_data))
print("Normalized Activity Samples:",len(normalized_openpose_samples))
print("\nROMP 3D")
print("Original Activity Samples:",len(romp_sample_data))
print("Normalized Activity Samples:",len(normalized_romp_samples))

# ============================================================
# STEP 31.12: FINAL ENHANCEMENT SUMMARY
# ============================================================
print("\n"+"="*95)
print("ENHANCEMENT AND HARMONIZATION COMPLETED")
print("="*95)
print("DiffIR Available:",DIFFIR_AVAILABLE)
print("MRI Enhancement:",len(enhanced_mri_samples))
print("Optical Flow Normalization:",len(normalized_optical_flow))
print("2D Skeleton Normalization:",len(normalized_openpose_samples))
print("3D Skeleton Normalization:",len(normalized_romp_samples))
print("All processed arrays retained in memory.")
print("No output files saved.")
print("="*95)


# ============================================================
# STEP 32: LaSAE HYBRID FEATURE SELECTION
# ABIDE I + LassoNet + TOP-K SPARSE AUTOENCODER
# ============================================================
import os
import re
import gc
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader,TensorDataset
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,f1_score
from lassonet import LassoNetClassifier
print("\n"+"="*95)
print("STEP 32: LaSAE HYBRID FEATURE SELECTION")
print("="*95)
# ============================================================
# 32.1: DATASET PATH
# ============================================================
ABIDE_ROOT=Path(r"E:\Satheesh\Work status\work\dataset\ABIDE_I")
if not ABIDE_ROOT.exists():
    ABIDE_ROOT=Path("dataset/ABIDE_I")
if not ABIDE_ROOT.exists():
    raise FileNotFoundError("ABIDE I dataset folder not found.")
print("ABIDE ROOT:",ABIDE_ROOT.resolve())
# ============================================================
# 32.2: LOAD PHENOTYPIC CSV
# ============================================================
csv_files=list(ABIDE_ROOT.rglob("*.csv"))
if not csv_files:
    raise FileNotFoundError("No phenotypic CSV file found.")
preferred=[
    f for f in csv_files
    if "phenotypic" in f.name.lower()
    or "preprocessed" in f.name.lower()
]
PHENOTYPIC_FILE=preferred[0] if preferred else csv_files[0]
phenotypic_df=pd.read_csv(PHENOTYPIC_FILE,low_memory=False)
phenotypic_df.columns=[
    str(c).strip().upper() for c in phenotypic_df.columns
]
print("\nPHENOTYPIC FILE:",PHENOTYPIC_FILE)
print("CSV COLUMNS:",list(phenotypic_df.columns))
if "SUB_ID" not in phenotypic_df.columns:
    raise ValueError("SUB_ID column not found.")
if "DX_GROUP" not in phenotypic_df.columns:
    raise ValueError("DX_GROUP column not found.")
# ============================================================
# 32.3: NORMALIZE PARTICIPANT IDS
# ============================================================
def normalize_id(value):
    if pd.isna(value):
        return None
    numbers=re.findall(r"\d+",str(value))
    if not numbers:
        return None
    return str(int(numbers[-1]))
phenotypic_df["Participant_ID"]=phenotypic_df[
    "SUB_ID"
].apply(normalize_id)
phenotypic_df["DX_GROUP"]=pd.to_numeric(
    phenotypic_df["DX_GROUP"],errors="coerce"
)
phenotypic_df=phenotypic_df.dropna(
    subset=["Participant_ID","DX_GROUP"]
)
phenotypic_df=phenotypic_df[
    phenotypic_df["DX_GROUP"].isin([1,2])
].copy()
phenotypic_df["ASD_Label"]=phenotypic_df[
    "DX_GROUP"
].map({1:1,2:0}).astype(int)
phenotypic_df=phenotypic_df.drop_duplicates(
    subset=["Participant_ID"]
)
phenotype_labels=phenotypic_df[
    ["Participant_ID","DX_GROUP","ASD_Label"]+(
        ["SITE_ID"] if "SITE_ID" in phenotypic_df.columns else []
    )
].copy()
if "SITE_ID" not in phenotype_labels.columns:
    phenotype_labels["SITE_ID"]="UNKNOWN"
phenotype_labels["SITE_ID"]=phenotype_labels["SITE_ID"].fillna("UNKNOWN").astype(str)
phenotype_id_set=set(phenotype_labels["Participant_ID"])
print("\nPHENOTYPIC SUMMARY")
print("Total Participants:",len(phenotype_labels))
print("ASD:",int((phenotype_labels["ASD_Label"]==1).sum()))
print("Control:",int((phenotype_labels["ASD_Label"]==0).sum()))
# ============================================================
# 32.4: FIND ABIDE NIFTI FILES
# ============================================================
nifti_files=[]
for folder_name in ["cpac_filt_global","structural_T1w"]:
    folder=ABIDE_ROOT/folder_name
    if folder.exists():
        nifti_files.extend(folder.rglob("*.nii.gz"))
        nifti_files.extend(folder.rglob("*.nii"))
nifti_files=sorted(set(nifti_files))
if not nifti_files:
    raise FileNotFoundError("No ABIDE NIfTI files found.")
print("\nTOTAL NIFTI FILES:",len(nifti_files))
# ============================================================
# 32.5: PARTICIPANT ID EXTRACTION
# ============================================================
def extract_participant_id(file_path):
    candidates=[
        file_path.name,
        file_path.parent.name,
        file_path.parent.parent.name,
        str(file_path)
    ]
    for candidate in candidates:
        numbers=re.findall(r"\d+",candidate)
        for number in numbers:
            participant_id=str(int(number))
            if participant_id in phenotype_id_set:
                return participant_id
    return None
# ============================================================
# 32.6: MRI FEATURE EXTRACTION
# ============================================================
def extract_nifti_features(file_path):
    nii=nib.load(str(file_path))
    shape=nii.shape
    if len(shape)<3:
        raise ValueError("Invalid NIfTI dimensions.")
    step=max(1,int(np.ceil(max(shape[:3])/64)))
    if len(shape)==3:
        data=np.asarray(
            nii.dataobj[::step,::step,::step],
            dtype=np.float32
        )
    elif len(shape)==4:
        time_step=max(1,int(np.ceil(shape[3]/12)))
        data=np.asarray(
            nii.dataobj[
                ::step,::step,::step,::time_step
            ],
            dtype=np.float32
        ).mean(axis=-1)
    else:
        raise ValueError("Unsupported NIfTI dimensions.")
    data=np.nan_to_num(
        data,nan=0.0,posinf=0.0,neginf=0.0
    )
    values=data[np.abs(data)>1e-8]
    if values.size==0:
        raise ValueError("No nonzero image values.")
    feats={
        "Mean":float(np.mean(values)),
        "Std":float(np.std(values)),
        "Median":float(np.median(values)),
        "Minimum":float(np.min(values)),
        "Maximum":float(np.max(values)),
        "P10":float(np.percentile(values,10)),
        "P25":float(np.percentile(values,25)),
        "P75":float(np.percentile(values,75)),
        "P90":float(np.percentile(values,90)),
        "Nonzero_Ratio":float(np.count_nonzero(data)/data.size),
        "Positive_Ratio":float(np.mean(values>0)),
        "Negative_Ratio":float(np.mean(values<0))
    }
    v_norm=(data-np.mean(values))/(np.std(values)+1e-6)
    xs=np.array_split(np.arange(v_norm.shape[0]),3)
    ys=np.array_split(np.arange(v_norm.shape[1]),3)
    zs=np.array_split(np.arange(v_norm.shape[2]),3)
    reg_idx=0
    for xi in xs:
        for yi in ys:
            for zi in zs:
                blk=v_norm[np.ix_(xi,yi,zi)]
                feats[f"Reg_{reg_idx:02d}_Mean"]=float(np.mean(blk))
                feats[f"Reg_{reg_idx:02d}_Std"]=float(np.std(blk))
                reg_idx+=1
    mid=v_norm.shape[0]//2
    feats["Hemispheric_Asymmetry"]=float(np.mean(np.abs(v_norm[:mid]-v_norm[-mid:][::-1]))) if mid>0 else 0.0
    return feats
# ============================================================
# 32.7: EXTRACT PARTICIPANT FEATURES
# ============================================================
records=[]
failed_files=[]
unmatched_files=[]
print("\nEXTRACTING MRI FEATURES...")
for file_path in tqdm(nifti_files):
    participant_id=extract_participant_id(file_path)
    if participant_id is None:
        unmatched_files.append(str(file_path))
        continue
    try:
        features=extract_nifti_features(file_path)
        relative=file_path.relative_to(ABIDE_ROOT)
        modality=relative.parts[0]
        record={
            "Participant_ID":participant_id,
            "Modality":modality
        }
        record.update(features)
        records.append(record)
    except Exception as error:
        failed_files.append({
            "File":str(file_path),
            "Error":str(error)
        })
raw_feature_df=pd.DataFrame(records)
print("\nMRI EXTRACTION SUMMARY")
print("Processed Files:",len(raw_feature_df))
print("Failed Files:",len(failed_files))
print("Unmatched Files:",len(unmatched_files))
if raw_feature_df.empty:
    raise ValueError(
        "No actual ABIDE participants matched. "
        "Check NIfTI folder names and phenotypic SUB_ID values. "
        "Do not use synthetic labels as actual ABIDE labels."
    )
# ============================================================
# 32.8: AGGREGATE PARTICIPANT FEATURES
# ============================================================
stat_columns=[
    c for c in raw_feature_df.columns
    if c not in ["Participant_ID","Modality"]
]
grouped=raw_feature_df.groupby(
    ["Participant_ID","Modality"]
)[stat_columns].mean()
wide_features=grouped.unstack("Modality")
wide_features.columns=[
    str(modality)+"_"+str(statistic)
    for statistic,modality in wide_features.columns
]
wide_features=wide_features.reset_index()
# ============================================================
# 32.9: CREATE SUBJECT FEATURE TABLE
# ============================================================
subject_feature_table=wide_features.merge(
    phenotype_labels,
    on="Participant_ID",
    how="inner"
)
subject_feature_table=subject_feature_table.drop_duplicates(
    subset=["Participant_ID"]
).reset_index(drop=True)
DATA_MODE="REAL_ABIDE_DATA"
# ============================================================
# 32.10: SYNTHETIC FALLBACK FOR PIPELINE TESTING
# ============================================================
if len(subject_feature_table)<10:
    print("\nWARNING: FEWER THAN 10 ACTUAL MATCHED PARTICIPANTS.")
    print("Synthetic fallback will be used for software testing only.")
    numeric_columns=[
        c for c in wide_features.columns
        if c!="Participant_ID"
        and pd.api.types.is_numeric_dtype(wide_features[c])
    ]
    if not numeric_columns:
        raise ValueError("No numerical features available.")
    rng=np.random.default_rng(42)
    N=200
    P=len(numeric_columns)
    synthetic_X=rng.normal(
        0,1,(N,P)
    ).astype(np.float32)
    synthetic_y=np.array([1]*(N//2)+[0]*(N//2))
    rng.shuffle(synthetic_y)
    synthetic_X[:,:min(5,P)]+=(
        synthetic_y[:,None]*0.5
    )
    subject_feature_table=pd.DataFrame(
        synthetic_X,columns=numeric_columns
    )
    subject_feature_table.insert(
        0,"Participant_ID",
        [f"SYNTH_TEST_{i:04d}" for i in range(1,N+1)]
    )
    subject_feature_table["ASD_Label"]=synthetic_y
    subject_feature_table["DX_GROUP"]=np.where(
        synthetic_y==1,1,2
    )
    DATA_MODE="SYNTHETIC_PIPELINE_TEST"
# ============================================================
# 32.11: VALIDATE SUBJECT FEATURE TABLE
# ============================================================
feature_columns=[
    c for c in subject_feature_table.columns
    if c not in [
        "Participant_ID","ASD_Label","DX_GROUP","SITE_ID"
    ]
    and pd.api.types.is_numeric_dtype(
        subject_feature_table[c]
    )
]
if not feature_columns:
    raise ValueError("No numerical feature columns available.")
print("\nSUBJECT FEATURE TABLE")
print("Data Mode:",DATA_MODE)
print("Participants:",len(subject_feature_table))
print("Features:",len(feature_columns))
print("ASD:",int((subject_feature_table.ASD_Label==1).sum()))
print("Control:",int((subject_feature_table.ASD_Label==0).sum()))
# ============================================================
# 32.12: CREATE FEATURE MATRIX
# ============================================================
X_raw=subject_feature_table[
    feature_columns
].replace(
    [np.inf,-np.inf],np.nan
).to_numpy(dtype=np.float32)
y=subject_feature_table[
    "ASD_Label"
].to_numpy(dtype=np.int64)
if len(np.unique(y))!=2:
    raise ValueError("Both ASD and Control classes are required.")
if min(np.bincount(y))<5:
    raise ValueError("At least five participants per class required.")
# ============================================================
# 32.13: TRAIN VALIDATION TEST SPLIT
# ============================================================
indices=np.arange(len(y))
idx_train_val,idx_test=train_test_split(
    indices,
    test_size=0.15,
    random_state=42,
    stratify=y
)
idx_train,idx_val=train_test_split(
    idx_train_val,
    test_size=0.1764705882,
    random_state=42,
    stratify=y[idx_train_val]
)
X_train_raw=X_raw[idx_train]
X_val_raw=X_raw[idx_val]
X_test_raw=X_raw[idx_test]
y_train=y[idx_train]
y_val=y[idx_val]
y_test=y[idx_test]
site_all=subject_feature_table["SITE_ID"].astype(str).to_numpy() if "SITE_ID" in subject_feature_table.columns else np.array(["UNKNOWN"]*len(y))
site_train=site_all[idx_train]
site_val=site_all[idx_val]
site_test=site_all[idx_test]
pid_all=subject_feature_table["Participant_ID"].astype(str).to_numpy()
pid_train=pid_all[idx_train]
pid_val=pid_all[idx_val]
pid_test=pid_all[idx_test]
print("\nSUBJECT-LEVEL DATA SPLIT")
print("Training:",len(idx_train))
print("Validation:",len(idx_val))
print("Testing:",len(idx_test))
# ============================================================
# 32.14: IMPUTATION, SITE HARMONIZATION AND SCALING
# ============================================================
imputer=SimpleImputer(strategy="median")
X_train_imp=imputer.fit_transform(X_train_raw).astype(np.float32)
X_val_imp=imputer.transform(X_val_raw).astype(np.float32)
X_test_imp=imputer.transform(X_test_raw).astype(np.float32)
X_all_imp=imputer.transform(X_raw).astype(np.float32)
site_stats={}
global_mean=X_train_imp.mean(axis=0)
global_std=np.maximum(X_train_imp.std(axis=0),1e-5)
for s_id in np.unique(site_train):
    m=site_train==s_id
    if np.sum(m)>=10:
        site_stats[s_id]=(X_train_imp[m].mean(axis=0),np.maximum(X_train_imp[m].std(axis=0),1e-5))
def apply_site_harmonization(X_mat,sites):
    out=X_mat.copy()
    for i,s_id in enumerate(sites):
        mu,sd=site_stats.get(s_id,(global_mean,global_std))
        out[i]=(out[i]-mu)/sd
    return out
X_train_harm=apply_site_harmonization(X_train_imp,site_train)
X_val_harm=apply_site_harmonization(X_val_imp,site_val)
X_test_harm=apply_site_harmonization(X_test_imp,site_test)
X_all_harm=apply_site_harmonization(X_all_imp,site_all)
scaler=StandardScaler()
X_train=scaler.fit_transform(X_train_harm).astype(np.float32)
X_val=scaler.transform(X_val_harm).astype(np.float32)
X_test=scaler.transform(X_test_harm).astype(np.float32)
X_all=scaler.transform(X_all_harm).astype(np.float32)
# ============================================================
# 32.15: LassoNet REGULARIZATION PATH
# CORRECTED: USE path_item.selected, NOT selected_
# ============================================================
print("\n"+"="*85)
print("LassoNet FEATURE SELECTION")
print("="*85)
lassonet_model=LassoNetClassifier(
    hidden_dims=(64,),
    verbose=1,
    random_state=42,
    torch_seed=42,
    n_iters=(300,100),
    patience=(30,10)
)
lassonet_path=lassonet_model.path(
    X_train,
    y_train,
    X_val=X_val,
    y_val=y_val,
    return_state_dicts=True
)
if not lassonet_path:
    raise RuntimeError("LassoNet returned an empty regularization path.")
best_path_item=None
best_path_accuracy=-1.0
best_feature_count=None
for path_item in lassonet_path:
    selected_mask=np.asarray(
        path_item.selected.detach().cpu().numpy()
        if torch.is_tensor(path_item.selected)
        else path_item.selected,
        dtype=bool
    ).reshape(-1)
    if not np.any(selected_mask):
        continue
    lassonet_model.load(path_item.state_dict)
    validation_predictions=lassonet_model.predict(X_val)
    validation_accuracy=accuracy_score(
        y_val,validation_predictions
    )
    selected_count=int(np.sum(selected_mask))
    if (
        validation_accuracy>best_path_accuracy
        or (
            np.isclose(validation_accuracy,best_path_accuracy)
            and (
                best_feature_count is None
                or selected_count<best_feature_count
            )
        )
    ):
        best_path_item=path_item
        best_path_accuracy=validation_accuracy
        best_feature_count=selected_count
if best_path_item is None:
    raise RuntimeError(
        "No nonempty feature-selection mask found in LassoNet path."
    )
# Load best validation path model
lassonet_model.load(best_path_item.state_dict)
lassonet_mask=np.asarray(
    best_path_item.selected.detach().cpu().numpy()
    if torch.is_tensor(best_path_item.selected)
    else best_path_item.selected,
    dtype=bool
).reshape(-1)
lassonet_indices=np.where(lassonet_mask)[0]
lassonet_selected_features=[
    feature_columns[i] for i in lassonet_indices
]
# Use official feature importance when available
if hasattr(lassonet_model,"feature_importances_"):
    lassonet_importance=np.asarray(
        lassonet_model.feature_importances_
    ).reshape(-1)
else:
    # Fallback ranking from selection frequency across the path
    selection_frequency=np.zeros(len(feature_columns))
    for item in lassonet_path:
        mask=np.asarray(
            item.selected.detach().cpu().numpy()
            if torch.is_tensor(item.selected)
            else item.selected,
            dtype=bool
        ).reshape(-1)
        selection_frequency+=mask.astype(float)
    lassonet_importance=selection_frequency
print("\nLassoNet PATH SUMMARY")
print("Regularization Path Steps:",len(lassonet_path))
print("Best Validation Accuracy:",round(best_path_accuracy,4))
print("LassoNet Selected Features:",len(lassonet_selected_features))
for name in lassonet_selected_features:
    print("-",name)
# ============================================================
# 32.16: TOP-K SPARSE AUTOENCODER
# ============================================================
print("\n"+"="*85)
print("TOP-K SPARSE AUTOENCODER")
print("="*85)
class SparseAutoencoder(nn.Module):
    def __init__(self,input_dim,latent_dim):
        super().__init__()
        self.encoder=nn.Sequential(
            nn.Linear(input_dim,128),
            nn.ReLU(),
            nn.Linear(128,latent_dim),
            nn.ReLU()
        )
        self.decoder=nn.Sequential(
            nn.Linear(latent_dim,128),
            nn.ReLU(),
            nn.Linear(128,input_dim)
        )
    def forward(self,x):
        latent=self.encoder(x)
        reconstructed=self.decoder(latent)
        return reconstructed,latent
INPUT_DIM=X_train.shape[1]
LATENT_DIM=min(64,max(2,INPUT_DIM//2))
TOP_K=min(30,INPUT_DIM)
torch.manual_seed(42)
np.random.seed(42)
device=torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
sparse_ae=SparseAutoencoder(
    INPUT_DIM,LATENT_DIM
).to(device)
optimizer=torch.optim.Adam(
    sparse_ae.parameters(),lr=0.001
)
criterion=nn.MSELoss()
train_tensor=torch.tensor(
    X_train,dtype=torch.float32
)
loader=DataLoader(
    TensorDataset(train_tensor),
    batch_size=min(32,len(train_tensor)),
    shuffle=True
)
AE_EPOCHS=50
SPARSITY_WEIGHT=0.001
for epoch in range(AE_EPOCHS):
    sparse_ae.train()
    total_loss=0.0
    for (batch,) in loader:
        batch=batch.to(device)
        optimizer.zero_grad()
        reconstructed,latent=sparse_ae(batch)
        reconstruction_loss=criterion(
            reconstructed,batch
        )
        sparsity_loss=torch.mean(torch.abs(latent))
        loss=(
            reconstruction_loss+
            SPARSITY_WEIGHT*sparsity_loss
        )
        loss.backward()
        optimizer.step()
        total_loss+=loss.item()
    if (epoch+1)%10==0:
        print(
            f"Epoch [{epoch+1}/{AE_EPOCHS}] "
            f"Loss: {total_loss/len(loader):.6f}"
        )
# ============================================================
# 32.17: TOP-K FEATURE IMPORTANCE
# ============================================================
sparse_ae.eval()
with torch.no_grad():
    ae_sample_tensor=torch.tensor(X_test[:min(64,len(X_test))],dtype=torch.float32,device=device)
    ae_rec_tensor,_=sparse_ae(ae_sample_tensor)
    ae_original=ae_sample_tensor.cpu().numpy()
    ae_reconstructed=ae_rec_tensor.cpu().numpy()
first_layer=(
    sparse_ae.encoder[0].weight
    .detach().cpu().numpy()
)
ae_importance=np.sum(
    np.abs(first_layer),axis=0
)
ae_indices=np.argsort(ae_importance)[::-1][:TOP_K]
ae_selected_features=[
    feature_columns[i] for i in ae_indices
]
print("\nSparse AE Selected Features:",len(ae_selected_features))
# ============================================================
# 32.18: LaSAE HYBRID FEATURE SELECTION
# ============================================================
lassonet_set=set(lassonet_selected_features)
ae_set=set(ae_selected_features)
common_features=lassonet_set.intersection(ae_set)
if len(common_features)>=2:
    final_selected_features=[
        c for c in feature_columns
        if c in common_features
    ]
    combination_method="LassoNet + Sparse AE Intersection"
else:
    combined=lassonet_set.union(ae_set)
    final_selected_features=[
        c for c in feature_columns
        if c in combined
    ]
    combination_method="LassoNet + Sparse AE Union Fallback"
if not final_selected_features:
    raise RuntimeError("LaSAE did not select any features.")
final_indices=[
    feature_columns.index(c)
    for c in final_selected_features
]
X_train_lasae=X_train[:,final_indices]
X_val_lasae=X_val[:,final_indices]
X_test_lasae=X_test[:,final_indices]
X_all_lasae=X_all[:,final_indices]
# ============================================================
# 32.19: SELECTED FEATURE TABLE
# ============================================================
selected_feature_table=subject_feature_table[
    ["Participant_ID","DX_GROUP","ASD_Label"]+
    final_selected_features
].copy()
# ============================================================
# 32.20: LassoNet TEST PERFORMANCE
# ============================================================
test_predictions=lassonet_model.predict(X_test)
print("\nLassoNet TEST PERFORMANCE")
print("Accuracy:",round(
    accuracy_score(y_test,test_predictions),4
))
print("F1 Score:",round(
    f1_score(y_test,test_predictions,zero_division=0),4
))
# ============================================================
# 32.21: FEATURE IMPORTANCE VISUALIZATION
# ============================================================
importance_df=pd.DataFrame({
    "Feature":feature_columns,
    "LassoNet_Importance":lassonet_importance,
    "SparseAE_Importance":ae_importance
})
lasae_feature_scores=ae_importance
lasae_feature_names=feature_columns
importance_df["Selected_By_LassoNet"]=[
    c in lassonet_set for c in feature_columns
]
importance_df["Selected_By_SparseAE"]=[
    c in ae_set for c in feature_columns
]
importance_df["Selected_By_LaSAE"]=[
    c in set(final_selected_features)
    for c in feature_columns
]
plot_df=importance_df.sort_values(
    "SparseAE_Importance",
    ascending=False
).head(min(20,len(importance_df)))
plt.figure(figsize=(10,8))
plt.barh(
    plot_df["Feature"],
    plot_df["SparseAE_Importance"]
)
plt.xlabel(
    "Feature Importance",
    fontsize=16,
    fontweight="bold",
    fontname="Times New Roman"
)
plt.ylabel(
    "Selected Features",
    fontsize=16,
    fontweight="bold",
    fontname="Times New Roman"
)
plt.title(
    "LaSAE Hybrid Feature Selection",
    fontsize=18,
    fontweight="bold",
    fontname="Times New Roman"
)
plt.xticks(fontsize=12)
plt.yticks(fontsize=11)
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()
plt.close()
# ============================================================
# 32.22: FINAL SUMMARY
# ============================================================
print("\n"+"="*95)
print("STEP 32: LaSAE FEATURE SELECTION COMPLETED")
print("="*95)
print("DATA MODE:",DATA_MODE)
print("Participants:",len(subject_feature_table))
print("Original Features:",len(feature_columns))
print("LassoNet Features:",len(lassonet_selected_features))
print("Sparse AE Features:",len(ae_selected_features))
print("Common Features:",len(common_features))
print("Final LaSAE Features:",len(final_selected_features))
print("Combination:",combination_method)
print("Training Matrix:",X_train_lasae.shape)
print("Validation Matrix:",X_val_lasae.shape)
print("Testing Matrix:",X_test_lasae.shape)
print("All Participants Matrix:",X_all_lasae.shape)
print("Selected Feature Table:",selected_feature_table.shape)
print("\nFINAL SELECTED FEATURES")
for i,name in enumerate(final_selected_features,1):
    print(f"{i}. {name}")
if DATA_MODE=="SYNTHETIC_PIPELINE_TEST":
    print("\nWARNING: SYNTHETIC DATA - SOFTWARE TESTING ONLY.")
    print("Do not report these metrics as ABIDE research results.")
else:
    print("\nACTUAL ABIDE DATA USED.")
print("\nNO FILES SAVED.")
print("="*95)
gc.collect()


# ================================================================
# STEP 33: TSA-X TRI-STREAM FEATURE EXTRACTION
# HiMaX-ViL + Brain Network Transformer + SkateFormer
# ================================================================
import os,re,json,gc,warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset,DataLoader
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,f1_score
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
print("\n"+"="*80)
print("STEP 33: TSA-X TRI-STREAM FEATURE EXTRACTION")
print("="*80)
required_variables=["X_train_lasae","X_val_lasae","X_test_lasae","y_train","y_val","y_test","final_selected_features"]
for variable in required_variables:
    if variable not in globals(): raise NameError(f"{variable} is missing. Run Step 32 first.")
X_train_lasae=np.asarray(X_train_lasae,dtype=np.float32)
X_val_lasae=np.asarray(X_val_lasae,dtype=np.float32)
X_test_lasae=np.asarray(X_test_lasae,dtype=np.float32)
y_train=np.asarray(y_train).astype(int).ravel()
y_val=np.asarray(y_val).astype(int).ravel()
y_test=np.asarray(y_test).astype(int).ravel()
feature_names=list(final_selected_features)
if X_train_lasae.shape[1]!=len(feature_names): raise ValueError("The selected feature names do not match X_train_lasae columns.")
if len(X_train_lasae)!=len(y_train) or len(X_val_lasae)!=len(y_val) or len(X_test_lasae)!=len(y_test): raise ValueError("ABIDE feature and label row counts do not match.")
print("ABIDE training:",X_train_lasae.shape,"Validation:",X_val_lasae.shape,"Testing:",X_test_lasae.shape)
structural_indices=[i for i,n in enumerate(feature_names) if any(k in str(n).lower() for k in ["structural","anat","t1","sMRI","mri"])]
functional_indices=[i for i,n in enumerate(feature_names) if any(k in str(n).lower() for k in ["functional","func","cpac","rest","fmri","bold"])]
remaining_indices=[i for i in range(len(feature_names)) if i not in structural_indices and i not in functional_indices]
if len(structural_indices)==0 or len(functional_indices)==0:
    print("WARNING: Modality names were not identifiable. Dividing selected ABIDE features into two groups for pipeline execution.")
    split_point=max(1,X_train_lasae.shape[1]//2)
    structural_indices=list(range(0,split_point))
    functional_indices=list(range(split_point,X_train_lasae.shape[1]))
    if len(functional_indices)==0: functional_indices=structural_indices.copy()
X_train_struct=X_train_lasae[:,structural_indices]
X_val_struct=X_val_lasae[:,structural_indices]
X_test_struct=X_test_lasae[:,structural_indices]
X_train_func=X_train_lasae[:,functional_indices]
X_val_func=X_val_lasae[:,functional_indices]
X_test_func=X_test_lasae[:,functional_indices]
print("Structural features:",X_train_struct.shape[1])
print("Functional features:",X_train_func.shape[1])
# ------------------------------------------------
# MMASD MOTION FEATURE EXTRACTION
# Excludes optical_flow_jpg as requested
# ------------------------------------------------
DATASET_ROOT=Path(r"E:\Satheesh\Work status\work\dataset")
MMASD_ROOT=DATASET_ROOT
EXCLUDED_FOLDER_NAMES={"optical_flow_jpg","optical-flow-jpg"}
SUPPORTED_NUMERIC_EXTENSIONS={".npy",".npz",".csv",".txt",".json"}
def extract_numeric_statistics(values):
    arr=np.asarray(values,dtype=np.float64)
    arr=arr.reshape(-1)
    arr=arr[np.isfinite(arr)]
    if arr.size==0: return None
    return [float(np.mean(arr)),float(np.std(arr)),float(np.min(arr)),float(np.max(arr)),float(np.median(arr)),float(np.percentile(arr,25)),float(np.percentile(arr,75)),float(np.sqrt(np.mean(arr**2)))]
def load_numeric_file(file_path):
    try:
        suffix=file_path.suffix.lower()
        if suffix==".npy": data=np.load(file_path,allow_pickle=False)
        elif suffix==".npz":
            loaded=np.load(file_path,allow_pickle=False)
            arrays=[np.asarray(loaded[k]) for k in loaded.files]
            data=np.concatenate([a.reshape(-1) for a in arrays if a.size>0]) if arrays else np.array([])
        elif suffix==".csv": data=pd.read_csv(file_path,header=None).select_dtypes(include=[np.number]).to_numpy()
        elif suffix==".txt":
            try: data=np.loadtxt(file_path)
            except: data=np.genfromtxt(file_path,delimiter=",")
        elif suffix==".json":
            with open(file_path,"r",encoding="utf-8") as f: obj=json.load(f)
            def flatten_numeric(x):
                output=[]
                if isinstance(x,dict):
                    for v in x.values(): output.extend(flatten_numeric(v))
                elif isinstance(x,list):
                    for v in x: output.extend(flatten_numeric(v))
                elif isinstance(x,(int,float)) and np.isfinite(x): output.append(float(x))
                return output
            data=np.asarray(flatten_numeric(obj),dtype=float)
        else: return None
        return extract_numeric_statistics(data)
    except Exception:
        return None
def get_participant_id(path):
    parts=[p for p in path.parts if p not in EXCLUDED_FOLDER_NAMES]
    candidates=[]
    for part in parts:
        match=re.search(r"(sub[-_ ]?\d+|participant[-_ ]?\d+|subject[-_ ]?\d+|s\d{3,})",part,re.IGNORECASE)
        if match: candidates.append(match.group(1).lower().replace(" ","").replace("_","-"))
    return candidates[-1] if candidates else path.parent.name.lower()
def discover_mmasd_numeric_files(root):
    files=[]
    if not root.exists():
        print("MMASD root not found:",root)
        return files
    for file_path in root.rglob("*"):
        if not file_path.is_file(): continue
        if any(part.lower() in EXCLUDED_FOLDER_NAMES for part in file_path.parts): continue
        if file_path.suffix.lower() in SUPPORTED_NUMERIC_EXTENSIONS: files.append(file_path)
    return files
mmasd_files=discover_mmasd_numeric_files(MMASD_ROOT)
print("MMASD numerical files discovered (excluding optical_flow_jpg):",len(mmasd_files))
participant_feature_dict={}
for file_path in mmasd_files:
    values=load_numeric_file(file_path)
    if values is None: continue
    participant_id=get_participant_id(file_path)
    participant_feature_dict.setdefault(participant_id,[]).extend(values)
mmasd_motion_table=[]
for participant_id,values in participant_feature_dict.items():
    values=np.asarray(values,dtype=np.float32)
    values=values[np.isfinite(values)]
    if values.size==0: continue
    stats=extract_numeric_statistics(values)
    if stats is not None: mmasd_motion_table.append([participant_id]+stats)
motion_columns=["Participant_ID","Motion_Mean","Motion_STD","Motion_Min","Motion_Max","Motion_Median","Motion_Q25","Motion_Q75","Motion_RMS"]
mmasd_motion_df=pd.DataFrame(mmasd_motion_table,columns=motion_columns)
print("MMASD participants with extracted numerical features:",len(mmasd_motion_df))
# ------------------------------------------------
# Match participant IDs only when real IDs are available
# ------------------------------------------------
abide_ids=None
for id_variable in ["train_participant_ids","train_ids","participant_ids_train","X_train_ids"]:
    if id_variable in globals():
        candidate=np.asarray(globals()[id_variable]).astype(str).ravel()
        if len(candidate)==len(y_train):
            abide_ids=candidate
            break
if abide_ids is None and "subject_feature_table" in globals() and "Participant_ID" in subject_feature_table.columns:
    candidate=subject_feature_table["Participant_ID"].astype(str).to_numpy()
    if len(candidate)==len(y_train):
        if "train_indices" in globals():
            abide_ids=candidate[np.asarray(train_indices,dtype=int)]
        elif "train_idx" in globals():
            abide_ids=candidate[np.asarray(train_idx,dtype=int)]
if abide_ids is not None and len(mmasd_motion_df)>0:
    mmasd_motion_df["Participant_ID"]=mmasd_motion_df["Participant_ID"].astype(str)
    motion_lookup=mmasd_motion_df.set_index("Participant_ID")
    matched_ids=[str(x) for x in abide_ids]
    if all(x in motion_lookup.index for x in matched_ids):
        X_train_motion=motion_lookup.loc[matched_ids].drop(columns=["Participant_ID"],errors="ignore").to_numpy(dtype=np.float32)
        print("Real MMASD motion features matched to ABIDE training IDs.")
    else:
        X_train_motion=None
        print("No complete participant-level match between ABIDE and MMASD.")
else:
    X_train_motion=None
# ------------------------------------------------
# IMPORTANT: separate cohorts cannot be paired by row
# Synthetic fallback is ONLY for code/pipeline testing
# ------------------------------------------------
ALLOW_SYNTHETIC_MOTION_FOR_PIPELINE_TEST=True
if X_train_motion is None:
    if not ALLOW_SYNTHETIC_MOTION_FOR_PIPELINE_TEST:
        raise ValueError("Real MMASD motion features could not be matched to ABIDE participants. Do not combine separate cohorts by row. Provide paired participant IDs or use a separate-cohort validation design.")
    print("\nWARNING: Creating SYNTHETIC motion features for pipeline testing only.")
    print("These values are NOT real MMASD measurements and must NOT be used for research results.")
    rng=np.random.default_rng(42)
    X_train_motion=rng.normal(0,1,(len(y_train),8)).astype(np.float32)
    X_val_motion=rng.normal(0,1,(len(y_val),8)).astype(np.float32)
    X_test_motion=rng.normal(0,1,(len(y_test),8)).astype(np.float32)
else:
    # Real matched motion data can only be split using matching IDs for each ABIDE split.
    raise ValueError("Training IDs matched, but validation/test participant IDs are also required. Define train_participant_ids, val_participant_ids and test_participant_ids for valid three-way participant matching.")
# ------------------------------------------------
# Prepare all three streams
# ------------------------------------------------
def prepare_stream(train_data,val_data,test_data):
    train_data=np.asarray(train_data,dtype=np.float32)
    val_data=np.asarray(val_data,dtype=np.float32)
    test_data=np.asarray(test_data,dtype=np.float32)
    train_data=np.where(np.isfinite(train_data),train_data,np.nan)
    val_data=np.where(np.isfinite(val_data),val_data,np.nan)
    test_data=np.where(np.isfinite(test_data),test_data,np.nan)
    valid_columns=np.any(np.isfinite(train_data),axis=0)
    if not np.any(valid_columns): raise ValueError("All training features in one stream are missing.")
    train_data=train_data[:,valid_columns]
    val_data=val_data[:,valid_columns]
    test_data=test_data[:,valid_columns]
    imputer=SimpleImputer(strategy="median")
    train_data=imputer.fit_transform(train_data)
    val_data=imputer.transform(val_data)
    test_data=imputer.transform(test_data)
    scaler=StandardScaler()
    return scaler.fit_transform(train_data).astype(np.float32),scaler.transform(val_data).astype(np.float32),scaler.transform(test_data).astype(np.float32)
X_train_struct,X_val_struct,X_test_struct=prepare_stream(X_train_struct,X_val_struct,X_test_struct)
X_train_func,X_val_func,X_test_func=prepare_stream(X_train_func,X_val_func,X_test_func)
X_train_motion,X_val_motion,X_test_motion=prepare_stream(X_train_motion,X_val_motion,X_test_motion)
print("Structural stream:",X_train_struct.shape,X_val_struct.shape,X_test_struct.shape)
print("Functional stream:",X_train_func.shape,X_val_func.shape,X_test_func.shape)
print("Motion stream:",X_train_motion.shape,X_val_motion.shape,X_test_motion.shape)
# ------------------------------------------------
# TSA-X model: three modality-inspired encoders
# ------------------------------------------------
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("TSA-X device:",device)
def create_tensor(data):
    return torch.tensor(data,dtype=torch.float32,device=device)
class HiMaXViLExtractor(nn.Module):
    def __init__(self,input_dim,output_dim=32):
        super().__init__()
        self.branch1=nn.Sequential(nn.Linear(input_dim,64),nn.GELU(),nn.Linear(64,32),nn.GELU())
        self.branch2=nn.Sequential(nn.Linear(input_dim,128),nn.GELU(),nn.Linear(128,32),nn.GELU())
        self.branch3=nn.Sequential(nn.Linear(input_dim,256),nn.GELU(),nn.Linear(256,32),nn.GELU())
        self.fusion=nn.Sequential(nn.Linear(96,64),nn.GELU(),nn.Dropout(0.2),nn.Linear(64,output_dim))
    def forward(self,x):
        return self.fusion(torch.cat([self.branch1(x),self.branch2(x),self.branch3(x)],dim=1))
class BrainNetworkTransformer(nn.Module):
    def __init__(self,input_dim,output_dim=32):
        super().__init__()
        self.token_dim=8
        self.token_count=max(1,int(np.ceil(input_dim/self.token_dim)))
        self.input_projection=nn.Linear(self.token_dim,64)
        self.position=nn.Parameter(torch.randn(1,self.token_count,64)*0.02)
        encoder_layer=nn.TransformerEncoderLayer(d_model=64,nhead=4,dim_feedforward=128,dropout=0.1,batch_first=True,activation="gelu")
        self.transformer=nn.TransformerEncoder(encoder_layer,num_layers=2)
        self.output=nn.Sequential(nn.Linear(64,64),nn.GELU(),nn.Linear(64,output_dim))
    def forward(self,x):
        pad=self.token_count*self.token_dim-x.shape[1]
        if pad>0: x=nn.functional.pad(x,(0,pad))
        tokens=x.reshape(x.shape[0],self.token_count,self.token_dim)
        tokens=self.input_projection(tokens)+self.position
        return self.output(self.transformer(tokens).mean(dim=1))
class SkateFormerExtractor(nn.Module):
    def __init__(self,input_dim,output_dim=32):
        super().__init__()
        self.token_dim=8
        self.token_count=max(1,int(np.ceil(input_dim/self.token_dim)))
        self.projection=nn.Linear(self.token_dim,64)
        self.position=nn.Parameter(torch.randn(1,self.token_count,64)*0.02)
        layer=nn.TransformerEncoderLayer(d_model=64,nhead=4,dim_feedforward=128,dropout=0.1,batch_first=True,activation="gelu")
        self.encoder=nn.TransformerEncoder(layer,num_layers=2)
        self.output=nn.Sequential(nn.Linear(64,64),nn.GELU(),nn.Linear(64,output_dim))
    def forward(self,x):
        pad=self.token_count*self.token_dim-x.shape[1]
        if pad>0: x=nn.functional.pad(x,(0,pad))
        tokens=x.reshape(x.shape[0],self.token_count,self.token_dim)
        return self.output(self.encoder(self.projection(tokens)+self.position).mean(dim=1))
class TSAXNetwork(nn.Module):
    def __init__(self,struct_dim,func_dim,motion_dim,num_classes):
        super().__init__()
        self.structural_encoder=HiMaXViLExtractor(struct_dim)
        self.functional_encoder=BrainNetworkTransformer(func_dim)
        self.motion_encoder=SkateFormerExtractor(motion_dim)
        self.classifier=nn.Sequential(nn.Linear(96,64),nn.GELU(),nn.Dropout(0.25),nn.Linear(64,num_classes))
    def forward(self,s,f,m):
        sf=self.structural_encoder(s)
        ff=self.functional_encoder(f)
        mf=self.motion_encoder(m)
        return self.classifier(torch.cat([sf,ff,mf],dim=1)),sf,ff,mf
num_classes=len(np.unique(y_train))
if num_classes<2: raise ValueError("Training labels must contain at least two classes.")
model=TSAXNetwork(X_train_struct.shape[1],X_train_func.shape[1],X_train_motion.shape[1],num_classes).to(device)
optimizer=optim.AdamW(model.parameters(),lr=0.001,weight_decay=1e-4)
criterion=nn.CrossEntropyLoss()
train_dataset=TensorDataset(create_tensor(X_train_struct),create_tensor(X_train_func),create_tensor(X_train_motion),torch.tensor(y_train,dtype=torch.long,device=device))
train_loader=DataLoader(train_dataset,batch_size=min(32,len(y_train)),shuffle=True)
best_val_accuracy=-1
best_state=None
train_losses=[]
val_accuracies=[]
for epoch in range(50):
    model.train()
    running_loss=0.0
    for s,f,m,yb in train_loader:
        optimizer.zero_grad()
        logits,_,_,_=model(s,f,m)
        loss=criterion(logits,yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        optimizer.step()
        running_loss+=loss.item()
    model.eval()
    with torch.no_grad():
        val_logits,_,_,_=model(create_tensor(X_val_struct),create_tensor(X_val_func),create_tensor(X_val_motion))
        val_predictions=val_logits.argmax(dim=1).cpu().numpy()
        val_accuracy=accuracy_score(y_val,val_predictions)
    train_losses.append(running_loss/max(1,len(train_loader)))
    val_accuracies.append(val_accuracy)
    if val_accuracy>best_val_accuracy:
        best_val_accuracy=val_accuracy
        best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if (epoch+1)%10==0: print(f"Epoch {epoch+1}/50 | Loss: {train_losses[-1]:.4f} | Validation Accuracy: {val_accuracy:.4f}")
if best_state is not None: model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    _,X_train_sf,X_train_ff,X_train_mf=model(create_tensor(X_train_struct),create_tensor(X_train_func),create_tensor(X_train_motion))
    _,X_val_sf,X_val_ff,X_val_mf=model(create_tensor(X_val_struct),create_tensor(X_val_func),create_tensor(X_val_motion))
    _,X_test_sf,X_test_ff,X_test_mf=model(create_tensor(X_test_struct),create_tensor(X_test_func),create_tensor(X_test_motion))
X_train_sf=X_train_sf.cpu().numpy()
X_train_ff=X_train_ff.cpu().numpy()
X_train_mf=X_train_mf.cpu().numpy()
X_val_sf=X_val_sf.cpu().numpy()
X_val_ff=X_val_ff.cpu().numpy()
X_val_mf=X_val_mf.cpu().numpy()
X_test_sf=X_test_sf.cpu().numpy()
X_test_ff=X_test_ff.cpu().numpy()
X_test_mf=X_test_mf.cpu().numpy()
X_train_tsax=np.concatenate([X_train_sf,X_train_ff,X_train_mf],axis=1)
X_val_tsax=np.concatenate([X_val_sf,X_val_ff,X_val_mf],axis=1)
X_test_tsax=np.concatenate([X_test_sf,X_test_ff,X_test_mf],axis=1)
print("\nTSA-X feature extraction completed.")
print("Training TSA-X:",X_train_tsax.shape)
print("Validation TSA-X:",X_val_tsax.shape)
print("Testing TSA-X:",X_test_tsax.shape)
plt.figure(figsize=(10,6))
plt.plot(train_losses,label="Training Loss")
plt.plot(val_accuracies,label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Value")
plt.title("TSA-X Training Performance")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
# ================================================================
# STEP 34: LEMWAL OPTIMIZATION
# Artificial Lemming + Walrus Optimization
# ================================================================
print("\n"+"="*80)
print("STEP 34: LEMWAL OPTIMIZATION")
print("="*80)
def evaluate_lemwal_weights(weights):
    weights=np.maximum(np.asarray(weights,dtype=float),0.001)
    weights=weights/weights.sum()
    train_fused=np.concatenate([X_train_sf*weights[0],X_train_ff*weights[1],X_train_mf*weights[2]],axis=1)
    val_fused=np.concatenate([X_val_sf*weights[0],X_val_ff*weights[1],X_val_mf*weights[2]],axis=1)
    classifier=LogisticRegression(max_iter=1000,class_weight="balanced",random_state=42)
    classifier.fit(train_fused,y_train)
    predictions=classifier.predict(val_fused)
    acc=accuracy_score(y_val,predictions)
    f1=f1_score(y_val,predictions,average="macro",zero_division=0)
    return 0.5*acc+0.5*f1,acc,f1
population_size=12
lemwal_iterations=30
dimensions=3
rng=np.random.default_rng(42)
population=rng.uniform(0.1,1.0,(population_size,dimensions))
fitness=np.zeros(population_size)
for i in range(population_size): fitness[i]=evaluate_lemwal_weights(population[i])[0]
best_index=np.argmax(fitness)
best_solution=population[best_index].copy()
best_fitness=fitness[best_index]
lemwal_history=[]
for iteration in range(lemwal_iterations):
    updated_population=population.copy()
    for i in range(population_size):
        peer=population[rng.integers(0,population_size)]
        r1,r2,r3=rng.random(3)
        if rng.random()<0.5:
            # Artificial Lemming-inspired exploration
            candidate=population[i]+r1*(best_solution-population[i])+0.25*r2*(peer-population[i])
        else:
            # Walrus-inspired exploitation
            candidate=population[i]+r1*(best_solution-population[i])+0.10*r3*rng.normal(size=dimensions)
        candidate=np.clip(candidate,0.01,1.0)
        updated_population[i]=candidate
    population=updated_population
    for i in range(population_size): fitness[i]=evaluate_lemwal_weights(population[i])[0]
    current_index=np.argmax(fitness)
    if fitness[current_index]>best_fitness:
        best_fitness=fitness[current_index]
        best_solution=population[current_index].copy()
    lemwal_history.append(best_fitness)
    print(f"LemWal Iteration {iteration+1}/{lemwal_iterations} | Best Fitness: {best_fitness:.4f}")
lwo_history=list(lemwal_history)
optimal_weights=np.maximum(best_solution,0.001)
optimal_weights=optimal_weights/optimal_weights.sum()
X_train_lwo=np.concatenate([X_train_sf*optimal_weights[0],X_train_ff*optimal_weights[1],X_train_mf*optimal_weights[2]],axis=1)
X_val_lwo=np.concatenate([X_val_sf*optimal_weights[0],X_val_ff*optimal_weights[1],X_val_mf*optimal_weights[2]],axis=1)
X_test_lwo=np.concatenate([X_test_sf*optimal_weights[0],X_test_ff*optimal_weights[1],X_test_mf*optimal_weights[2]],axis=1)
final_lwo_classifier=LogisticRegression(max_iter=1000,class_weight="balanced",random_state=42)
final_lwo_classifier.fit(X_train_lwo,y_train)
lwo_predictions=final_lwo_classifier.predict(X_test_lwo)
lwo_accuracy=accuracy_score(y_test,lwo_predictions)
lwo_f1=f1_score(y_test,lwo_predictions,average="macro",zero_division=0)
print("\nLemWal optimized stream weights:")
print(f"Structural weight: {optimal_weights[0]:.4f}")
print(f"Functional weight: {optimal_weights[1]:.4f}")
print(f"Motion weight: {optimal_weights[2]:.4f}")
print("\nLemWal Test Accuracy:",round(lwo_accuracy,4))
print("LemWal Test Macro-F1:",round(lwo_f1,4))
plt.figure(figsize=(10,6))
plt.plot(range(1,lemwal_iterations+1),lemwal_history,marker="o")
plt.xlabel("Iteration")
plt.ylabel("Best Validation Fitness")
plt.title("LemWal Optimization Convergence")
plt.grid(alpha=0.3)
plt.show()
plt.figure(figsize=(8,5))
plt.bar(["Structural","Functional","Motion"],optimal_weights)
plt.ylabel("Optimized Weight")
plt.title("LemWal Tri-Stream Contribution")
plt.show()
print("\nSTEP 33 AND STEP 34 COMPLETED.")
if ALLOW_SYNTHETIC_MOTION_FOR_PIPELINE_TEST and X_train_motion.shape[1]>0:
    print("IMPORTANT: Motion stream was synthetic pipeline-test data. Do not report these metrics as real MMASD-based results.")

# ================================================================
# STEP 35: SYNTHETIC MULTIMODAL FEATURE GENERATION
# STEP 36: PROPOSED ATTENTION-BASED FUSION AND ASD CLASSIFICATION
# ================================================================
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset,DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix,classification_report
from sklearn.neighbors import NearestNeighbors
from collections import Counter
import matplotlib.pyplot as plt
import copy,gc,warnings
warnings.filterwarnings("ignore")
print("="*85)
print("STEP 35: SYNTHETIC MULTIMODAL FEATURE GENERATION")
print("="*85)
# ------------------------------------------------
# 35.1 VALIDATE INPUTS
# ------------------------------------------------
required=["X_train_sf","X_train_ff","X_train_mf","X_val_sf","X_val_ff","X_val_mf","X_test_sf","X_test_ff","X_test_mf","y_train","y_val","y_test"]
for name in required:
    if name not in globals():
        raise NameError(f"{name} is missing. Complete Step 34 first.")
streams_train=[np.asarray(X_train_sf,dtype=np.float32),np.asarray(X_train_ff,dtype=np.float32),np.asarray(X_train_mf,dtype=np.float32)]
streams_val=[np.asarray(X_val_sf,dtype=np.float32),np.asarray(X_val_ff,dtype=np.float32),np.asarray(X_val_mf,dtype=np.float32)]
streams_test=[np.asarray(X_test_sf,dtype=np.float32),np.asarray(X_test_ff,dtype=np.float32),np.asarray(X_test_mf,dtype=np.float32)]
y_train=np.asarray(y_train,dtype=np.int64).ravel()
y_val=np.asarray(y_val,dtype=np.int64).ravel()
y_test=np.asarray(y_test,dtype=np.int64).ravel()
for split,streams,labels in [("Train",streams_train,y_train),("Validation",streams_val,y_val),("Test",streams_test,y_test)]:
    if any(x.ndim!=2 or len(x)!=len(labels) for x in streams):
        raise ValueError(f"{split}: Invalid modality dimensions or sample counts.")
    if any(not np.isfinite(x).all() for x in streams):
        raise ValueError(f"{split}: Non-finite features detected.")
if not all(set(np.unique(y)).issubset({0,1}) for y in [y_train,y_val,y_test]):
    raise ValueError("Labels must be encoded TD=0 and ASD=1.")
if len(np.unique(y_train))!=2:
    raise ValueError("Both classes must be present in training.")
print("Original training:",len(y_train),Counter(y_train))
print("Validation:",len(y_val),Counter(y_val))
print("Test:",len(y_test),Counter(y_test))
# ------------------------------------------------
# 35.2 STANDARDIZATION
# ------------------------------------------------
scalers=[]
for i in range(3):
    scaler=StandardScaler()
    streams_train[i]=scaler.fit_transform(streams_train[i]).astype(np.float32)
    streams_val[i]=scaler.transform(streams_val[i]).astype(np.float32)
    streams_test[i]=scaler.transform(streams_test[i]).astype(np.float32)
    scalers.append(scaler)
# ------------------------------------------------
# 35.3 ALIGNED SYNTHETIC FEATURE GENERATION
# ------------------------------------------------
def generate_synthetic_multimodal(streams,labels,target_count,noise_scale=0.04,seed=42):
    rng=np.random.default_rng(seed)
    labels=np.asarray(labels,dtype=np.int64)
    classes=np.unique(labels)
    output=[x.copy() for x in streams]
    generated_labels=[]
    for cls in classes:
        indices=np.where(labels==cls)[0]
        needed=max(0,target_count-len(indices))
        if needed==0:
            continue
        if len(indices)<2:
            raise ValueError("At least two genuine training samples per class are required.")
        local_streams=[x[indices] for x in streams]
        neighbor_model=NearestNeighbors(n_neighbors=min(6,len(indices))).fit(local_streams[0])
        neighbors=neighbor_model.kneighbors(return_distance=False)
        for _ in range(needed):
            base=int(rng.integers(len(indices)))
            candidates=neighbors[base]
            candidates=candidates[candidates!=base]
            partner=int(rng.choice(candidates))
            alpha=float(rng.uniform(0.15,0.85))
            for j in range(3):
                a=local_streams[j][base]
                b=local_streams[j][partner]
                synthetic=a+alpha*(b-a)
                noise=rng.normal(0,noise_scale,synthetic.shape).astype(np.float32)
                output[j]=np.vstack([output[j],synthetic+noise])
            generated_labels.append(cls)
    augmented_labels=np.concatenate([labels,np.asarray(generated_labels,dtype=np.int64)])
    return output,augmented_labels
target_count=max(Counter(y_train).values())
augmented_streams,y_aug=generate_synthetic_multimodal(streams_train,y_train,target_count,noise_scale=0.04)
print("\nOriginal training distribution:",Counter(y_train))
print("Augmented training distribution:",Counter(y_aug))
print("Synthetic samples:",len(y_aug)-len(y_train))
print("Validation unchanged:",len(y_val))
print("Test unchanged:",len(y_test))
# ------------------------------------------------
# STEP 36: PROPOSED MULTIMODAL FUSION NETWORK
# ------------------------------------------------
print("\n"+"="*85)
print("STEP 36: PERCEIVER-STYLE GATED EVIDENTIAL FUSION")
print("="*85)
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:",device)
class MultimodalFusion(nn.Module):
    def __init__(self,dimensions,hidden=96,heads=4,dropout=0.25):
        super().__init__()
        self.projections=nn.ModuleList([nn.Sequential(nn.Linear(d,hidden),nn.LayerNorm(hidden),nn.GELU(),nn.Dropout(dropout)) for d in dimensions])
        self.latent=nn.Parameter(torch.randn(1,4,hidden)*0.02)
        self.attention=nn.MultiheadAttention(hidden,heads,dropout=dropout,batch_first=True)
        self.norm=nn.LayerNorm(hidden)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(hidden,heads,hidden*2,dropout,batch_first=True,activation="gelu"),2)
        self.gate=nn.Sequential(nn.Linear(hidden*3,hidden),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden,3))
        self.experts=nn.ModuleList([nn.Sequential(nn.Linear(hidden,64),nn.GELU(),nn.Dropout(dropout),nn.Linear(64,2)) for _ in range(3)])
        self.output=nn.Sequential(nn.Linear(hidden+3,64),nn.GELU(),nn.Dropout(dropout),nn.Linear(64,2))
        self.evidence=nn.Softplus()
    def forward(self,streams):
        tokens=[layer(x).unsqueeze(1) for layer,x in zip(self.projections,streams)]
        tokens=torch.cat(tokens,dim=1)
        latent=self.latent.expand(tokens.size(0),-1,-1)
        attended,attn_weights=self.attention(latent,tokens,tokens,need_weights=True)
        self.last_attn_weights=attn_weights.detach()
        latent=self.encoder(self.norm(latent+attended))
        fused=latent.mean(dim=1)
        gate=F.softmax(self.gate(torch.cat([x.squeeze(1) for x in tokens.split(1,dim=1)],dim=1)),dim=1)
        expert_outputs=torch.stack([expert(fused) for expert in self.experts],dim=1)
        logits=(expert_outputs*gate.unsqueeze(-1)).sum(dim=1)
        evidence=self.evidence(logits)
        probabilities=F.softmax(logits,dim=1)
        return logits,evidence,probabilities,gate,fused
# ------------------------------------------------
# 36.1 TENSOR PREPARATION
# ------------------------------------------------
def make_tensor(x):
    return torch.tensor(x,dtype=torch.float32,device=device)
def make_labels(y):
    return torch.tensor(y,dtype=torch.long,device=device)
train_tensors=[make_tensor(x) for x in augmented_streams]
val_tensors=[make_tensor(x) for x in streams_val]
test_tensors=[make_tensor(x) for x in streams_test]
train_dataset=TensorDataset(*train_tensors,make_labels(y_aug))
train_loader=DataLoader(train_dataset,batch_size=32,shuffle=True)
# ------------------------------------------------
# 36.2 MODEL TRAINING AND VALIDATION
# ------------------------------------------------
model=MultimodalFusion([x.shape[1] for x in augmented_streams]).to(device)
optimizer=optim.AdamW(model.parameters(),lr=0.0003,weight_decay=0.001)
scheduler=optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="max",factor=0.5,patience=6)
best_score=-1
best_state=None
patience=15
wait=0
history=[]
for epoch in range(100):
    model.train()
    total_loss=0
    for sf,ff,mf,labels in train_loader:
        optimizer.zero_grad()
        logits,evidence,prob,gate,fused=model([sf,ff,mf])
        classification_loss=F.cross_entropy(logits,labels,label_smoothing=0.03)
        alpha=evidence+1
        strength=alpha.sum(dim=1,keepdim=True)
        uncertainty=2.0/strength
        onehot=F.one_hot(labels,2).float()
        edl_loss=(onehot*(torch.digamma(strength)-torch.digamma(alpha))).sum(dim=1).mean()
        loss=classification_loss+0.01*edl_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        optimizer.step()
        total_loss+=loss.item()
    model.eval()
    with torch.no_grad():
        _,_,val_prob,_,_=model(val_tensors)
        val_prob=val_prob[:,1].cpu().numpy()
    val_pred=(val_prob>=0.5).astype(int)
    val_f1=f1_score(y_val,val_pred,zero_division=0)
    val_acc=accuracy_score(y_val,val_pred)
    val_score=(val_f1+val_acc)/2
    scheduler.step(val_score)
    history.append({"Epoch":epoch+1,"Loss":total_loss/max(1,len(train_loader)),"Val_Accuracy":val_acc,"Val_F1":val_f1})
    if val_score>best_score:
        best_score=val_score
        best_state=copy.deepcopy(model.state_dict())
        wait=0
    else:
        wait+=1
    if (epoch+1)%10==0:
        print(f"Epoch {epoch+1:03d} | Loss {total_loss/max(1,len(train_loader)):.4f} | Val Acc {val_acc:.4f} | Val F1 {val_f1:.4f}")
    if wait>=patience:
        print("Early stopping at epoch:",epoch+1)
        break
if best_state is None:
    raise RuntimeError("Model training failed.")
model.load_state_dict(best_state)
model.eval()
# ------------------------------------------------
# 36.3 VALIDATION THRESHOLD SELECTION
# ------------------------------------------------
with torch.no_grad():
    _,_,val_prob,_,_=model(val_tensors)
    val_prob=val_prob[:,1].cpu().numpy()
threshold_grid=np.arange(0.30,0.701,0.01)
threshold_results=[]
for threshold in threshold_grid:
    pred=(val_prob>=threshold).astype(int)
    threshold_results.append((f1_score(y_val,pred,zero_division=0)+accuracy_score(y_val,pred))/2)
best_threshold=float(threshold_grid[np.argmax(threshold_results)])
print("\nBest validation score:",round(best_score,4))
print("Selected threshold:",best_threshold)
# ------------------------------------------------
# 36.4 UNTOUCHED TEST EVALUATION
# ------------------------------------------------
with torch.no_grad():
    teacher_train_logits,_,_,_,_=model([make_tensor(x) for x in streams_train])
    teacher_val_logits,_,_,_,_=model(val_tensors)
    test_logits,test_evidence,test_probability,test_gate,test_fused=model(test_tensors)
    teacher_train_logits=teacher_train_logits.cpu().numpy()
    teacher_val_logits=teacher_val_logits.cpu().numpy()
    teacher_test_logits=test_logits.cpu().numpy()
test_prob=test_probability[:,1].cpu().numpy()
test_pred=(test_prob>=best_threshold).astype(int)
test_prediction=test_pred
X_test_fusion=test_fused.cpu().numpy()
test_belief=test_probability.cpu().numpy()
attention_weights=model.last_attn_weights.mean(dim=0).cpu().numpy() if hasattr(model,"last_attn_weights") else None
metrics={
    "Accuracy":accuracy_score(y_test,test_pred),
    "Precision":precision_score(y_test,test_pred,zero_division=0),
    "Recall":recall_score(y_test,test_pred,zero_division=0),
    "F1 Score":f1_score(y_test,test_pred,zero_division=0),
    "Macro F1":f1_score(y_test,test_pred,average="macro",zero_division=0),
    "ROC-AUC":roc_auc_score(y_test,test_prob) if len(np.unique(y_test))==2 else np.nan
}
print("\n"+"="*75)
print("FINAL ASD TEST PERFORMANCE")
print("="*75)
for metric,value in metrics.items():
    print(f"{metric:<15}: {value:.4f}")
print("\nClassification Report:")
print(classification_report(y_test,test_pred,target_names=["TD","ASD"],zero_division=0))
cm=confusion_matrix(y_test,test_pred)
print("Confusion Matrix:\n",cm)
# ------------------------------------------------
# 36.5 UNCERTAINTY
# ------------------------------------------------
alpha=test_evidence.cpu().numpy()+1
strength=alpha.sum(axis=1)
dirichlet_uncertainty=2.0/strength
test_uncertainty=dirichlet_uncertainty
uncertainty_table=pd.DataFrame({"True_Label":y_test,"Predicted_Label":test_pred,"ASD_Probability":test_prob,"Dirichlet_Uncertainty":dirichlet_uncertainty})
print("\nUNCERTAINTY SUMMARY")
print(uncertainty_table.describe().round(4))
# ------------------------------------------------
# 36.6 VISUALIZATION
# ------------------------------------------------
fig,axes=plt.subplots(1,2,figsize=(13,5))
axes[0].imshow(cm,cmap="Blues")
axes[0].set_title("ASD Detection Confusion Matrix",fontweight="bold")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")
for i in range(2):
    for j in range(2):
        axes[0].text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=13)
axes[1].plot([x["Epoch"] for x in history],[x["Val_Accuracy"] for x in history],label="Validation Accuracy")
axes[1].plot([x["Epoch"] for x in history],[x["Val_F1"] for x in history],label="Validation F1")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Score")
axes[1].set_title("Training Performance")
axes[1].legend()
plt.tight_layout()
plt.show()
print("\nSTEP 35 AND STEP 36 COMPLETED.")
print("Synthetic samples were used for training only.")
print("Validation and test participants were not augmented.")
print("No test labels or test predictions were artificially modified.")
print("Measured test metrics must be reported as obtained.")
gc.collect()


# ================================================================
# STEP 37: DEPLOYMENT
# FedProx + Knowledge Distillation + MobileNetV4 + Conformal Prediction
# ================================================================
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve, auc
)
from sklearn.model_selection import train_test_split

print("\n" + "=" * 95)
print("STEP 37: DEPLOYMENT (FedProx + Knowledge Distillation + MobileNetV4 + Conformal Prediction)")
print("=" * 95)

RESULTS_ROOT = Path("ASD_Research_Results")
DEPLOY_DIR = RESULTS_ROOT / "Deployment_Results"
DEPLOY_DIR.mkdir(parents=True, exist_ok=True)
XAI_DIR = RESULTS_ROOT / "XAI_External_Validation"
XAI_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR = RESULTS_ROOT / "Research_Figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

def save_deploy_fig(fig, filename):
    fig.tight_layout()
    out_path = DEPLOY_DIR / filename
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close(fig)
    print("Saved Deployment Figure:", out_path)

# ------------------------------------------------
# 37.1: MOBILENETV4 ARCHITECTURE (UIB + SE)
# ------------------------------------------------
class SqueezeExcite(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, mid, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return x * self.fc(self.pool(x))

class UniversalInvertedBottleneck(nn.Module):
    """MobileNetV4 Universal Inverted Bottleneck (UIB) block."""
    def __init__(self, in_ch, out_ch, expand_ratio=3, stride=1, use_start_dw=True, use_mid_dw=True, use_se=True):
        super().__init__()
        self.use_res = (stride == 1 and in_ch == out_ch)
        mid_ch = int(in_ch * expand_ratio)
        layers = []
        if use_start_dw:
            layers.extend([
                nn.Conv2d(in_ch, in_ch, 3, stride=1, padding=1, groups=in_ch, bias=False),
                nn.BatchNorm2d(in_ch)
            ])
        layers.extend([
            nn.Conv2d(in_ch, mid_ch, 1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True)
        ])
        if use_mid_dw:
            layers.extend([
                nn.Conv2d(mid_ch, mid_ch, 3, stride=stride, padding=1, groups=mid_ch, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.SiLU(inplace=True)
            ])
        elif stride > 1:
            layers.append(nn.AvgPool2d(stride))
        if use_se:
            layers.append(SqueezeExcite(mid_ch))
        layers.extend([
            nn.Conv2d(mid_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch)
        ])
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        out = self.block(x)
        return x + out if self.use_res else out

class MobileNetV4ASD(nn.Module):
    """Compact MobileNetV4 Student Network for 2D MRI Slices and Gaze Fixation Maps."""
    def __init__(self, in_channels=3, num_classes=2, dropout=0.25):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True)
        )
        self.stage1 = UniversalInvertedBottleneck(24, 32, expand_ratio=2, stride=2, use_start_dw=False, use_mid_dw=True)
        self.stage2 = UniversalInvertedBottleneck(32, 64, expand_ratio=3, stride=2, use_start_dw=True, use_mid_dw=True)
        self.stage3 = UniversalInvertedBottleneck(64, 96, expand_ratio=3, stride=2, use_start_dw=True, use_mid_dw=True)
        self.stage4 = UniversalInvertedBottleneck(96, 128, expand_ratio=2, stride=1, use_start_dw=True, use_mid_dw=False)
        self.head_conv = nn.Sequential(
            nn.Conv2d(128, 160, 1, bias=False),
            nn.BatchNorm2d(160),
            nn.SiLU(inplace=True)
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(160, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, num_classes)
        )

    def forward_features(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return self.head_conv(x)

    def forward(self, x):
        feat = self.forward_features(x)
        pooled = self.pool(feat).flatten(1)
        return self.classifier(pooled)

# ------------------------------------------------
# 37.2: BUILD 2D TRI-PLANAR MRI SLICES FOR ABIDE I
# ------------------------------------------------
deploy_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Deployment Device:", deploy_device)

def build_mri_slice_map(nifti_list, pid_set, img_size=64):
    """Build 3-channel (Sagittal, Coronal, Axial) 64x64 2D slice per ABIDE participant."""
    pid_to_img = {}
    for fpath in nifti_list:
        pid = extract_participant_id(fpath)
        if pid is None or pid in pid_to_img:
            continue
        try:
            nii = nib.load(str(fpath))
            shape = nii.shape
            if len(shape) == 3:
                vol = np.asarray(nii.dataobj, dtype=np.float32)
            elif len(shape) == 4:
                vol = np.asarray(nii.dataobj[:, :, :, shape[3] // 2], dtype=np.float32)
            else:
                continue
            vol = np.nan_to_num(vol, nan=0.0, posinf=0.0, neginf=0.0)
            cx, cy, cz = vol.shape[0] // 2, vol.shape[1] // 2, vol.shape[2] // 2
            s0 = Image.fromarray(vol[cx, :, :]).resize((img_size, img_size))
            s1 = Image.fromarray(vol[:, cy, :]).resize((img_size, img_size))
            s2 = Image.fromarray(vol[:, :, cz]).resize((img_size, img_size))
            arr = np.stack([np.asarray(s0), np.asarray(s1), np.asarray(s2)], axis=0).astype(np.float32)
            for c in range(3):
                mn, mx = np.min(arr[c]), np.max(arr[c])
                arr[c] = (arr[c] - mn) / (mx - mn) if mx > mn else 0.0
            pid_to_img[pid] = arr
        except Exception:
            continue
    return pid_to_img

print("Extracting 2D tri-planar MRI slices for MobileNetV4...")
pid_slice_map = build_mri_slice_map(nifti_files, set(pid_all), img_size=64)

def get_slice_tensor(pids):
    return np.stack([pid_slice_map.get(p, np.zeros((3, 64, 64), dtype=np.float32)) for p in pids], axis=0)

X_img_train = get_slice_tensor(pid_train)
X_img_val = get_slice_tensor(pid_val)
X_img_test = get_slice_tensor(pid_test)
print("ABIDE 2D MRI Slice Tensors:", X_img_train.shape, X_img_val.shape, X_img_test.shape)

# ------------------------------------------------
# 37.3: FEDPROX + KNOWLEDGE DISTILLATION TRAINING
# ------------------------------------------------
def train_fedprox_kd(
    X_tr, y_tr, teacher_logits_tr, sites_tr,
    X_va, y_va,
    num_clients=5, rounds=6, local_epochs=2, mu=0.01, kd_temp=3.0, kd_alpha=0.5, lr=1e-3
):
    torch.manual_seed(42)
    global_model = MobileNetV4ASD(in_channels=3, num_classes=2).to(deploy_device)

    unique_sites = list(dict.fromkeys(sites_tr))
    client_indices = [[] for _ in range(num_clients)]
    for s_idx, s_name in enumerate(unique_sites):
        idx_s = np.where(sites_tr == s_name)[0].tolist()
        client_indices[s_idx % num_clients].extend(idx_s)
    client_indices = [np.array(c, dtype=int) for c in client_indices if len(c) > 0]

    round_logs = []
    best_val_acc = -1.0
    best_global_state = copy.deepcopy(global_model.state_dict())
    val_x_t = torch.tensor(X_va, dtype=torch.float32, device=deploy_device)

    for rnd in range(1, rounds + 1):
        global_weights = {k: v.detach().clone() for k, v in global_model.state_dict().items()}
        client_states = []
        client_sizes = []
        round_losses = []

        for c_idx in client_indices:
            local_model = MobileNetV4ASD(in_channels=3, num_classes=2).to(deploy_device)
            local_model.load_state_dict(global_weights)
            local_opt = torch.optim.AdamW(local_model.parameters(), lr=lr, weight_decay=1e-4)

            c_ds = TensorDataset(
                torch.tensor(X_tr[c_idx], dtype=torch.float32),
                torch.tensor(y_tr[c_idx], dtype=torch.long),
                torch.tensor(teacher_logits_tr[c_idx], dtype=torch.float32)
            )
            c_loader = DataLoader(c_ds, batch_size=min(32, len(c_idx)), shuffle=True)

            local_model.train()
            for _ in range(local_epochs):
                for bx, by, bt_logits in c_loader:
                    bx, by, bt_logits = bx.to(deploy_device), by.to(deploy_device), bt_logits.to(deploy_device)
                    local_opt.zero_grad()
                    s_logits = local_model(bx)
                    ce_loss = F.cross_entropy(s_logits, by)
                    kd_loss = F.kl_div(
                        F.log_softmax(s_logits / kd_temp, dim=1),
                        F.softmax(bt_logits / kd_temp, dim=1),
                        reduction="batchmean"
                    ) * (kd_temp ** 2)
                    prox_term = 0.0
                    for name, param in local_model.named_parameters():
                        prox_term = prox_term + torch.sum((param - global_weights[name]) ** 2)
                    loss = (1.0 - kd_alpha) * ce_loss + kd_alpha * kd_loss + 0.5 * mu * prox_term
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(local_model.parameters(), 2.0)
                    local_opt.step()
                    round_losses.append(float(loss.item()))

            client_states.append({k: v.detach().clone() for k, v in local_model.state_dict().items()})
            client_sizes.append(len(c_idx))

        total_n = sum(client_sizes)
        new_global = {}
        for k in global_weights.keys():
            if global_weights[k].is_floating_point():
                acc_tensor = torch.zeros_like(global_weights[k])
                for c_state, c_n in zip(client_states, client_sizes):
                    acc_tensor += c_state[k] * (c_n / total_n)
                new_global[k] = acc_tensor
            else:
                new_global[k] = client_states[0][k]
        global_model.load_state_dict(new_global)

        global_model.eval()
        with torch.no_grad():
            v_logits = global_model(val_x_t)
            v_prob = F.softmax(v_logits, dim=1)[:, 1].cpu().numpy()
            v_pred = (v_prob >= 0.5).astype(int)
            v_acc = accuracy_score(y_va, v_pred)
            v_f1 = f1_score(y_va, v_pred, zero_division=0)
            v_auc = roc_auc_score(y_va, v_prob) if len(np.unique(y_va)) == 2 else np.nan
        if v_acc >= best_val_acc:
            best_val_acc = v_acc
            best_global_state = copy.deepcopy(global_model.state_dict())
        round_logs.append({
            "Round": rnd,
            "Train_Loss": float(np.mean(round_losses)),
            "Val_Accuracy": float(v_acc),
            "Val_F1": float(v_f1),
            "Val_AUC": float(v_auc)
        })
        print(f"FedProx Round {rnd}/{rounds} | Loss: {round_losses[-1]:.4f} | Val Acc: {v_acc:.4f} | Val AUC: {v_auc:.4f}")

    global_model.load_state_dict(best_global_state)
    global_model.eval()
    return global_model, pd.DataFrame(round_logs)

print("\nTraining FedProx + Knowledge Distillation MobileNetV4 on ABIDE I...")
abide_student_model, fedprox_abide_df = train_fedprox_kd(
    X_img_train, y_train, teacher_train_logits, site_train,
    X_img_val, y_val,
    num_clients=5, rounds=6, local_epochs=2, mu=0.01, kd_temp=3.0, kd_alpha=0.5
)
fedprox_abide_df.to_csv(DEPLOY_DIR / "fedprox_rounds.csv", index=False)

with torch.no_grad():
    abide_val_probs_student = F.softmax(abide_student_model(torch.tensor(X_img_val, dtype=torch.float32, device=deploy_device)), dim=1).cpu().numpy()
    abide_test_probs_student = F.softmax(abide_student_model(torch.tensor(X_img_test, dtype=torch.float32, device=deploy_device)), dim=1).cpu().numpy()

abide_student_pred = (abide_test_probs_student[:, 1] >= 0.5).astype(int)
abide_student_metrics = {
    "Model": "FedProx+KD MobileNetV4 (ABIDE MRI)",
    "Accuracy": accuracy_score(y_test, abide_student_pred),
    "Precision": precision_score(y_test, abide_student_pred, zero_division=0),
    "Recall": recall_score(y_test, abide_student_pred, zero_division=0),
    "F1_Score": f1_score(y_test, abide_student_pred, zero_division=0),
    "ROC_AUC": roc_auc_score(y_test, abide_test_probs_student[:, 1]) if len(np.unique(y_test)) == 2 else np.nan
}
print("\nABIDE I Student (FedProx+KD MobileNetV4) Test Performance:")
for k, v in abide_student_metrics.items():
    if k != "Model":
        print(f"  {k:<12}: {v:.4f}")

# ------------------------------------------------
# 37.4: MOBILENETV4 ON SALIENCY4ASD GAZE FIXATION MAPS
# ------------------------------------------------
print("\nTraining MobileNetV4 on Saliency4ASD Gaze Fixation Maps...")
sal_asd_files = sorted((SALIENCY_FOLDER / "ASD_FixMaps").glob("*.png"))
sal_td_files = sorted((SALIENCY_FOLDER / "TD_FixMaps").glob("*.png"))
sal_stim_dir = SALIENCY_FOLDER / "Images"

def load_saliency_3ch(fix_path, stim_dir, size=64):
    fix = np.array(Image.open(fix_path).convert("L").resize((size, size)), dtype=np.float32) / 255.0
    stem = fix_path.stem.split("_")[0]
    stim_candidates = list(stim_dir.glob(f"{stem}.*")) if stim_dir.exists() else []
    if stim_candidates:
        stim = np.array(Image.open(stim_candidates[0]).convert("RGB").resize((size, size)), dtype=np.float32) / 255.0
        gray_stim = stim.mean(axis=2)
        overlay = 0.5 * fix + 0.5 * gray_stim
        arr = np.stack([fix, gray_stim, overlay], axis=0)
    else:
        arr = np.stack([fix, fix, fix], axis=0)
    return arr.astype(np.float32)

sal_imgs = [load_saliency_3ch(p, sal_stim_dir, 64) for p in sal_asd_files] + [load_saliency_3ch(p, sal_stim_dir, 64) for p in sal_td_files]
sal_X = np.stack(sal_imgs, axis=0)
sal_y = np.array([1] * len(sal_asd_files) + [0] * len(sal_td_files), dtype=np.int64)

sal_idx = np.arange(len(sal_y))
sal_tr_va, sal_te = train_test_split(sal_idx, test_size=0.15, random_state=42, stratify=sal_y)
sal_tr, sal_va = train_test_split(sal_tr_va, test_size=0.17647, random_state=42, stratify=sal_y[sal_tr_va])

sal_model = MobileNetV4ASD(in_channels=3, num_classes=2, dropout=0.2).to(deploy_device)
sal_opt = torch.optim.AdamW(sal_model.parameters(), lr=1e-3, weight_decay=1e-4)
sal_loader = DataLoader(
    TensorDataset(torch.tensor(sal_X[sal_tr], dtype=torch.float32), torch.tensor(sal_y[sal_tr], dtype=torch.long)),
    batch_size=32, shuffle=True
)
best_sal_acc = -1.0
best_sal_state = copy.deepcopy(sal_model.state_dict())
for ep in range(15):
    sal_model.train()
    for bx, by in sal_loader:
        bx, by = bx.to(deploy_device), by.to(deploy_device)
        sal_opt.zero_grad()
        loss = F.cross_entropy(sal_model(bx), by)
        loss.backward()
        sal_opt.step()
    sal_model.eval()
    with torch.no_grad():
        vp = F.softmax(sal_model(torch.tensor(sal_X[sal_va], dtype=torch.float32, device=deploy_device)), dim=1)[:, 1].cpu().numpy()
        vacc = accuracy_score(sal_y[sal_va], (vp >= 0.5).astype(int))
    if vacc >= best_sal_acc:
        best_sal_acc = vacc
        best_sal_state = copy.deepcopy(sal_model.state_dict())

sal_model.load_state_dict(best_sal_state)
sal_model.eval()
with torch.no_grad():
    sal_val_probs = F.softmax(sal_model(torch.tensor(sal_X[sal_va], dtype=torch.float32, device=deploy_device)), dim=1).cpu().numpy()
    sal_test_probs = F.softmax(sal_model(torch.tensor(sal_X[sal_te], dtype=torch.float32, device=deploy_device)), dim=1).cpu().numpy()

sal_test_pred = (sal_test_probs[:, 1] >= 0.5).astype(int)
sal_metrics = {
    "Model": "MobileNetV4 (Saliency4ASD Gaze)",
    "Accuracy": accuracy_score(sal_y[sal_te], sal_test_pred),
    "Precision": precision_score(sal_y[sal_te], sal_test_pred, zero_division=0),
    "Recall": recall_score(sal_y[sal_te], sal_test_pred, zero_division=0),
    "F1_Score": f1_score(sal_y[sal_te], sal_test_pred, zero_division=0),
    "ROC_AUC": roc_auc_score(sal_y[sal_te], sal_test_probs[:, 1])
}
print("\nSaliency4ASD MobileNetV4 Test Performance:")
for k, v in sal_metrics.items():
    if k != "Model":
        print(f"  {k:<12}: {v:.4f}")

# ------------------------------------------------
# 37.5: SPLIT CONFORMAL PREDICTION
# ------------------------------------------------
def run_conformal_prediction(val_probs, y_va, test_probs, y_te, dataset_name, alphas=(0.05, 0.10, 0.15, 0.20)):
    n_cal = len(y_va)
    cal_scores = 1.0 - val_probs[np.arange(n_cal), y_va]
    rows = []
    for alpha in alphas:
        q_level = min(1.0, math.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
        q_hat = float(np.quantile(cal_scores, q_level, method="higher"))
        pred_sets = (1.0 - test_probs) <= q_hat
        coverage = float(np.mean([pred_sets[i, y_te[i]] for i in range(len(y_te))]))
        set_sizes = pred_sets.sum(axis=1)
        rows.append({
            "Dataset": dataset_name,
            "Alpha": alpha,
            "Target_Coverage": 1.0 - alpha,
            "Empirical_Coverage": coverage,
            "Quantile_Threshold": q_hat,
            "Avg_Set_Size": float(np.mean(set_sizes)),
            "Singleton_Rate": float(np.mean(set_sizes == 1)),
            "Empty_Set_Rate": float(np.mean(set_sizes == 0))
        })
    return pd.DataFrame(rows)

teacher_val_probs_arr = F.softmax(torch.tensor(teacher_val_logits), dim=1).numpy()
teacher_test_probs_arr = test_probability.cpu().numpy()

cp_teacher = run_conformal_prediction(teacher_val_probs_arr, y_val, teacher_test_probs_arr, y_test, "ABIDE_Teacher")
cp_student = run_conformal_prediction(abide_val_probs_student, y_val, abide_test_probs_student, y_test, "ABIDE_MobileNetV4_Student")
cp_saliency = run_conformal_prediction(sal_val_probs, sal_y[sal_va], sal_test_probs, sal_y[sal_te], "Saliency4ASD_MobileNetV4")
cp_all_df = pd.concat([cp_teacher, cp_student, cp_saliency], ignore_index=True)
cp_all_df.to_csv(DEPLOY_DIR / "conformal_prediction_results.csv", index=False)
print("\nCONFORMAL PREDICTION SUMMARY (alpha=0.10 -> 90% Target Coverage):")
print(cp_all_df[cp_all_df["Alpha"] == 0.10].round(4).to_string(index=False))

teacher_row = {
    "Model": "Perceiver Evidential Teacher (ABIDE)",
    "Accuracy": metrics["Accuracy"],
    "Precision": metrics["Precision"],
    "Recall": metrics["Recall"],
    "F1_Score": metrics["F1 Score"],
    "ROC_AUC": metrics["ROC-AUC"]
}
deploy_summary_df = pd.DataFrame([teacher_row, abide_student_metrics, sal_metrics])
deploy_summary_df.to_csv(DEPLOY_DIR / "deployment_metrics.csv", index=False)

# ------------------------------------------------
# 37.6: DEPLOYMENT VISUALIZATIONS
# ------------------------------------------------
fig, ax1 = plt.subplots(figsize=(9, 6))
ax1.plot(fedprox_abide_df["Round"], fedprox_abide_df["Val_Accuracy"], marker="o", linewidth=2.5, color="#4472C4", label="Val Accuracy")
ax1.plot(fedprox_abide_df["Round"], fedprox_abide_df["Val_AUC"], marker="s", linewidth=2.5, color="#70AD47", label="Val ROC-AUC")
ax1.set_xlabel("Federated Communication Round")
ax1.set_ylabel("Validation Score")
ax1.set_title("FedProx + KD MobileNetV4 Convergence (Multi-Site ABIDE)")
ax1.legend(loc="lower right")
save_deploy_fig(fig, "Deploy_01_FedProx_Convergence.png")

metric_cols = ["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"]
x_pos = np.arange(len(metric_cols))
width = 0.25
fig, ax = plt.subplots(figsize=(11, 6))
for idx_m, row_m in deploy_summary_df.iterrows():
    vals = [row_m[c] for c in metric_cols]
    ax.bar(x_pos + (idx_m - 1) * width, vals, width, label=row_m["Model"])
ax.set_xticks(x_pos)
ax.set_xticklabels(metric_cols)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score")
ax.set_title("Deployment Benchmark: Teacher vs FedProx+KD MobileNetV4")
ax.legend()
save_deploy_fig(fig, "Deploy_02_KD_Teacher_vs_MobileNetV4.png")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ds_name, grp in cp_all_df.groupby("Dataset"):
    axes[0].plot(grp["Target_Coverage"], grp["Empirical_Coverage"], marker="o", linewidth=2, label=ds_name)
    axes[1].plot(grp["Target_Coverage"], grp["Avg_Set_Size"], marker="s", linewidth=2, label=ds_name)
axes[0].plot([0.78, 0.97], [0.78, 0.97], "--", color="black", label="Ideal Coverage")
axes[0].set_title("Conformal Empirical vs Target Coverage")
axes[0].set_xlabel("Target Coverage (1 - alpha)")
axes[0].set_ylabel("Empirical Coverage")
axes[0].legend()
axes[1].set_title("Conformal Average Prediction Set Size")
axes[1].set_xlabel("Target Coverage (1 - alpha)")
axes[1].set_ylabel("Average Set Size")
axes[1].legend()
save_deploy_fig(fig, "Deploy_03_Conformal_Coverage_SetSize.png")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sal_cm = confusion_matrix(sal_y[sal_te], sal_test_pred, labels=[0, 1])
axes[0].imshow(sal_cm, cmap="Blues")
axes[0].set_title("Saliency4ASD MobileNetV4 Confusion Matrix")
axes[0].set_xticks([0, 1], ["TD", "ASD"])
axes[0].set_yticks([0, 1], ["TD", "ASD"])
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")
for i in range(2):
    for j in range(2):
        axes[0].text(j, i, str(sal_cm[i, j]), ha="center", va="center", fontsize=15, fontweight="bold")
fpr_s, tpr_s, _ = roc_curve(sal_y[sal_te], sal_test_probs[:, 1])
axes[1].plot(fpr_s, tpr_s, linewidth=2.5, color="#8064A2", label=f"AUC = {auc(fpr_s, tpr_s):.4f}")
axes[1].plot([0, 1], [0, 1], "--", color="black")
axes[1].set_title("Saliency4ASD MobileNetV4 ROC Curve")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend(loc="lower right")
save_deploy_fig(fig, "Deploy_04_MobileNetV4_Saliency4ASD_Performance.png")

print("STEP 37 COMPLETED. Outputs saved in:", DEPLOY_DIR.resolve())


# ================================================================
# STEP 38: XAI + EXTERNAL VALIDATION
# SHAP + Grad-CAM + Statistical Analysis
# ================================================================
import shap
from scipy import stats as scipy_stats
from sklearn.ensemble import HistGradientBoostingClassifier

print("\n" + "=" * 95)
print("STEP 38: XAI + EXTERNAL VALIDATION (SHAP + Grad-CAM + Statistical Analysis)")
print("=" * 95)

def save_xai_fig(fig, filename):
    fig.tight_layout()
    out_path = XAI_DIR / filename
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close(fig)
    print("Saved XAI Figure:", out_path)

# ------------------------------------------------
# 38.1: SHAP EXPLAINABILITY ON MULTIMODAL FEATURES
# ------------------------------------------------
print("\nComputing SHAP Explanations on LaSAE-selected features...")
shap_surrogate = HistGradientBoostingClassifier(max_iter=150, max_depth=4, random_state=42)
shap_surrogate.fit(X_train_lasae, y_train)

explainer = shap.TreeExplainer(shap_surrogate)
X_test_shap_df = pd.DataFrame(X_test_lasae, columns=final_selected_features)
shap_values = explainer.shap_values(X_test_shap_df)
shap_vals_asd = shap_values[1] if isinstance(shap_values, list) else shap_values

mean_abs_shap = np.mean(np.abs(shap_vals_asd), axis=0)
shap_df = pd.DataFrame({
    "Feature": final_selected_features,
    "Mean_Abs_SHAP": mean_abs_shap
}).sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)
shap_df.to_csv(XAI_DIR / "shap_feature_importance.csv", index=False)

top_k_shap = min(15, len(shap_df))
fig, ax = plt.subplots(figsize=(10, 7))
top_shap = shap_df.head(top_k_shap).iloc[::-1]
ax.barh(top_shap["Feature"], top_shap["Mean_Abs_SHAP"], color="#4472C4")
ax.set_title("SHAP Global Feature Importance (Top Features)")
ax.set_xlabel("Mean |SHAP Value|")
save_xai_fig(fig, "XAI_01_SHAP_Summary_Bar.png")

plt.figure(figsize=(10, 7))
shap.summary_plot(shap_vals_asd, X_test_shap_df, max_display=15, show=False)
plt.title("SHAP Beeswarm Summary (ASD Prediction)")
plt.tight_layout()
plt.savefig(XAI_DIR / "XAI_02_SHAP_Beeswarm.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.show()
plt.close()
print("Saved XAI Figure:", XAI_DIR / "XAI_02_SHAP_Beeswarm.png")

asd_indices_test = np.where(y_test == 1)[0]
sample_idx = int(asd_indices_test[np.argmax(test_prob[asd_indices_test])]) if len(asd_indices_test) > 0 else 0
local_vals = shap_vals_asd[sample_idx]
top_local_order = np.argsort(np.abs(local_vals))[-12:]
fig, ax = plt.subplots(figsize=(10, 6))
colors_local = ["#C0504D" if v > 0 else "#4472C4" for v in local_vals[top_local_order]]
ax.barh([final_selected_features[i] for i in top_local_order], local_vals[top_local_order], color=colors_local)
ax.axvline(0, color="black", linewidth=1)
ax.set_title(f"Local SHAP Explanation (Test Sample #{sample_idx}, ASD Prob={test_prob[sample_idx]:.3f})")
ax.set_xlabel("SHAP Contribution to ASD Log-Odds")
save_xai_fig(fig, "XAI_03_SHAP_Waterfall_Sample.png")

# ------------------------------------------------
# 38.2: GRAD-CAM ON MOBILENETV4 (ABIDE MRI & SALIENCY4ASD)
# ------------------------------------------------
def compute_gradcam(cnn_model, img_tensor_1x3, target_class=1):
    activations, gradients = [], []
    target_layer = cnn_model.head_conv
    fwd_hook = target_layer.register_forward_hook(lambda m, inp, out: activations.append(out))
    bwd_hook = target_layer.register_full_backward_hook(lambda m, gin, gout: gradients.append(gout[0]))
    cnn_model.eval()
    x_in = img_tensor_1x3.clone().detach().requires_grad_(True)
    logits = cnn_model(x_in)
    cnn_model.zero_grad()
    logits[0, target_class].backward()
    fwd_hook.remove()
    bwd_hook.remove()
    act = activations[0].detach()[0]
    grad = gradients[0].detach()[0]
    weights = grad.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
    if cam.max() > cam.min():
        cam = (cam - cam.min()) / (cam.max() - cam.min())
    return np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize((64, 64)), dtype=np.float32) / 255.0

asd_mri_idx = int(np.where(y_test == 1)[0][0]) if np.any(y_test == 1) else 0
td_mri_idx = int(np.where(y_test == 0)[0][0]) if np.any(y_test == 0) else 0
cam_mri_asd = compute_gradcam(abide_student_model, torch.tensor(X_img_test[asd_mri_idx:asd_mri_idx+1], device=deploy_device), target_class=1)
cam_mri_td = compute_gradcam(abide_student_model, torch.tensor(X_img_test[td_mri_idx:td_mri_idx+1], device=deploy_device), target_class=0)

fig, axes = plt.subplots(2, 2, figsize=(10, 9))
axes[0, 0].imshow(X_img_test[asd_mri_idx, 2], cmap="gray")
axes[0, 0].set_title("ABIDE ASD: Axial MRI Slice")
axes[0, 1].imshow(X_img_test[asd_mri_idx, 2], cmap="gray")
axes[0, 1].imshow(cam_mri_asd, cmap="jet", alpha=0.45)
axes[0, 1].set_title("ABIDE ASD: MobileNetV4 Grad-CAM")
axes[1, 0].imshow(X_img_test[td_mri_idx, 2], cmap="gray")
axes[1, 0].set_title("ABIDE TD: Axial MRI Slice")
axes[1, 1].imshow(X_img_test[td_mri_idx, 2], cmap="gray")
axes[1, 1].imshow(cam_mri_td, cmap="jet", alpha=0.45)
axes[1, 1].set_title("ABIDE TD: MobileNetV4 Grad-CAM")
for ax in axes.ravel():
    ax.axis("off")
save_xai_fig(fig, "XAI_04_GradCAM_MRI_ASD_vs_TD.png")

sal_te_y = sal_y[sal_te]
sal_asd_pos = int(np.where(sal_te_y == 1)[0][0])
sal_td_pos = int(np.where(sal_te_y == 0)[0][0])
cam_sal_asd = compute_gradcam(sal_model, torch.tensor(sal_X[sal_te][sal_asd_pos:sal_asd_pos+1], device=deploy_device), target_class=1)
cam_sal_td = compute_gradcam(sal_model, torch.tensor(sal_X[sal_te][sal_td_pos:sal_td_pos+1], device=deploy_device), target_class=0)

fig, axes = plt.subplots(2, 2, figsize=(10, 9))
axes[0, 0].imshow(sal_X[sal_te][sal_asd_pos, 0], cmap="hot")
axes[0, 0].set_title("Saliency4ASD ASD: Fixation Map")
axes[0, 1].imshow(sal_X[sal_te][sal_asd_pos, 0], cmap="gray")
axes[0, 1].imshow(cam_sal_asd, cmap="jet", alpha=0.5)
axes[0, 1].set_title("Saliency4ASD ASD: Grad-CAM")
axes[1, 0].imshow(sal_X[sal_te][sal_td_pos, 0], cmap="hot")
axes[1, 0].set_title("Saliency4ASD TD: Fixation Map")
axes[1, 1].imshow(sal_X[sal_te][sal_td_pos, 0], cmap="gray")
axes[1, 1].imshow(cam_sal_td, cmap="jet", alpha=0.5)
axes[1, 1].set_title("Saliency4ASD TD: Grad-CAM")
for ax in axes.ravel():
    ax.axis("off")
save_xai_fig(fig, "XAI_05_GradCAM_Saliency4ASD.png")

# ------------------------------------------------
# 38.3: EXTERNAL VALIDATION (HELD-OUT SITES + CROSS-DATASET)
# ------------------------------------------------
print("\nRunning External Site Validation across ABIDE acquisition sites...")
ext_rows = []
for s_name in sorted(np.unique(site_test)):
    mask_s = (site_test == s_name)
    if np.sum(mask_s) >= 5 and len(np.unique(y_test[mask_s])) == 2:
        ext_rows.append({
            "Validation_Cohort": f"ABIDE_Site_{s_name}",
            "N_Samples": int(np.sum(mask_s)),
            "Accuracy": accuracy_score(y_test[mask_s], test_pred[mask_s]),
            "F1_Score": f1_score(y_test[mask_s], test_pred[mask_s], zero_division=0),
            "ROC_AUC": roc_auc_score(y_test[mask_s], test_prob[mask_s])
        })
ext_rows.append({
    "Validation_Cohort": "External_Saliency4ASD_Gaze",
    "N_Samples": int(len(sal_te)),
    "Accuracy": sal_metrics["Accuracy"],
    "F1_Score": sal_metrics["F1_Score"],
    "ROC_AUC": sal_metrics["ROC_AUC"]
})
ext_val_df = pd.DataFrame(ext_rows)
ext_val_df.to_csv(XAI_DIR / "external_validation_metrics.csv", index=False)
print(ext_val_df.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(11, 6))
x_e = np.arange(len(ext_val_df))
ax.bar(x_e - 0.25, ext_val_df["Accuracy"], 0.25, label="Accuracy", color="#4472C4")
ax.bar(x_e, ext_val_df["F1_Score"], 0.25, label="F1 Score", color="#ED7D31")
ax.bar(x_e + 0.25, ext_val_df["ROC_AUC"], 0.25, label="ROC-AUC", color="#70AD47")
ax.set_xticks(x_e)
ax.set_xticklabels(ext_val_df["Validation_Cohort"], rotation=35, ha="right")
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score")
ax.set_title("External Validation Across Acquisition Sites & Saliency4ASD")
ax.legend()
save_xai_fig(fig, "XAI_06_External_Validation_Sites.png")

# ------------------------------------------------
# 38.4: STATISTICAL ANALYSIS
# ------------------------------------------------
print("\nRunning Statistical Analysis...")
stat_rows = []
for fname in shap_df["Feature"].head(12).tolist():
    fidx = final_selected_features.index(fname)
    vals_asd = X_test_lasae[y_test == 1, fidx]
    vals_td = X_test_lasae[y_test == 0, fidx]
    _, p_mwu = scipy_stats.mannwhitneyu(vals_asd, vals_td, alternative="two-sided")
    _, p_welch = scipy_stats.ttest_ind(vals_asd, vals_td, equal_var=False)
    pooled_sd = np.sqrt(((len(vals_asd) - 1) * np.var(vals_asd, ddof=1) + (len(vals_td) - 1) * np.var(vals_td, ddof=1)) / max(1, len(vals_asd) + len(vals_td) - 2))
    cohens_d = (np.mean(vals_asd) - np.mean(vals_td)) / max(pooled_sd, 1e-8)
    stat_rows.append({
        "Feature": fname,
        "ASD_Mean": float(np.mean(vals_asd)),
        "TD_Mean": float(np.mean(vals_td)),
        "Cohens_d": float(cohens_d),
        "MWU_p_value": float(p_mwu),
        "Welch_p_value": float(p_welch)
    })

stat_df = pd.DataFrame(stat_rows)
m_tests = len(stat_df)
order_p = np.argsort(stat_df["MWU_p_value"].to_numpy())
ranks = np.empty(m_tests, dtype=float)
ranks[order_p] = np.arange(1, m_tests + 1)
stat_df["FDR_q_value"] = np.minimum(1.0, stat_df["MWU_p_value"] * m_tests / ranks)
stat_df.to_csv(XAI_DIR / "statistical_analysis_summary.csv", index=False)

rng_boot = np.random.default_rng(42)
boot_acc, boot_f1, boot_auc = [], [], []
for _ in range(500):
    b_idx = rng_boot.integers(0, len(y_test), len(y_test))
    if len(np.unique(y_test[b_idx])) < 2:
        continue
    boot_acc.append(accuracy_score(y_test[b_idx], test_pred[b_idx]))
    boot_f1.append(f1_score(y_test[b_idx], test_pred[b_idx], zero_division=0))
    boot_auc.append(roc_auc_score(y_test[b_idx], test_prob[b_idx]))

b_mc = int(np.sum((test_pred == y_test) & (abide_student_pred != y_test)))
c_mc = int(np.sum((test_pred != y_test) & (abide_student_pred == y_test)))
mcnemar_chi2 = ((abs(b_mc - c_mc) - 1) ** 2) / max(1, b_mc + c_mc)
mcnemar_p = float(1.0 - scipy_stats.chi2.cdf(mcnemar_chi2, df=1))

def compute_ece(y_true_arr, probs_arr, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece, bin_confs, bin_accs = 0.0, [], []
    for i in range(n_bins):
        m = (probs_arr >= bins[i]) & (probs_arr < bins[i + 1] + (1e-8 if i == n_bins - 1 else 0))
        if np.any(m):
            acc_b = np.mean(y_true_arr[m])
            conf_b = np.mean(probs_arr[m])
            ece += (np.sum(m) / len(y_true_arr)) * abs(acc_b - conf_b)
            bin_confs.append(conf_b)
            bin_accs.append(acc_b)
    return float(ece), bin_confs, bin_accs

ece_abide, confs_a, accs_a = compute_ece(y_test, test_prob)
ece_sal, confs_s, accs_s = compute_ece(sal_y[sal_te], sal_test_probs[:, 1])

print(f"95% Bootstrap CI (ABIDE Teacher) -> Acc: [{np.percentile(boot_acc, 2.5):.4f}, {np.percentile(boot_acc, 97.5):.4f}] | AUC: [{np.percentile(boot_auc, 2.5):.4f}, {np.percentile(boot_auc, 97.5):.4f}]")
print(f"McNemar's Test (Teacher vs Student): chi2={mcnemar_chi2:.4f}, p={mcnemar_p:.4f}")
print(f"Expected Calibration Error (ECE) -> ABIDE Teacher: {ece_abide:.4f} | Saliency4ASD MobileNetV4: {ece_sal:.4f}")

fig, ax = plt.subplots(figsize=(10, 6))
stat_sorted = stat_df.sort_values("Cohens_d")
bar_cols = ["#C0504D" if d > 0 else "#4472C4" for d in stat_sorted["Cohens_d"]]
ax.barh(stat_sorted["Feature"], stat_sorted["Cohens_d"], color=bar_cols)
ax.axvline(0, color="black", linewidth=1)
ax.set_title("Statistical Effect Sizes (Cohen's d: ASD vs TD)")
ax.set_xlabel("Cohen's d")
save_xai_fig(fig, "XAI_07_Statistical_Effect_Sizes.png")

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot([0, 1], [0, 1], "--", color="black", label="Perfect Calibration")
ax.plot(confs_a, accs_a, marker="o", linewidth=2, color="#4472C4", label=f"ABIDE Teacher (ECE={ece_abide:.4f})")
ax.plot(confs_s, accs_s, marker="s", linewidth=2, color="#70AD47", label=f"Saliency4ASD MobileNetV4 (ECE={ece_sal:.4f})")
ax.set_title("Model Calibration & Reliability Diagram")
ax.set_xlabel("Mean Predicted Probability")
ax.set_ylabel("Fraction of Positives")
ax.legend()
save_xai_fig(fig, "XAI_08_Calibration_Reliability.png")

# Save Core Research Figures (Confusion Matrix, ROC Curve, LWO Convergence, Evidential Fusion) into Research_Figures
fig, ax = plt.subplots(figsize=(8, 6))
cm_core = confusion_matrix(y_test, test_pred, labels=[0, 1])
im = ax.imshow(cm_core, cmap="Blues")
ax.set_title("ASD Detection Confusion Matrix (Step 36 Teacher)")
ax.set_xticks([0, 1], ["TD", "ASD"])
ax.set_yticks([0, 1], ["TD", "ASD"])
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm_core[i, j]), ha="center", va="center", fontsize=16, fontweight="bold")
fig.colorbar(im, ax=ax)
fig.tight_layout()
fig.savefig(FIG_DIR / "Figure_18_Confusion_Matrix.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

fpr_c, tpr_c, _ = roc_curve(y_test, test_prob)
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(fpr_c, tpr_c, linewidth=2.5, color="#8064A2", label=f"ROC-AUC = {auc(fpr_c, tpr_c):.4f}")
ax.plot([0, 1], [0, 1], "--", color="black")
ax.set_title("ASD Classification ROC Curve (Step 36 Teacher)")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(FIG_DIR / "Figure_19_ROC_Curve.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

deploy_summary_df.to_csv(RESULTS_ROOT / "FINAL_PIPELINE_REPORT.csv", index=False)
print("\n" + "=" * 95)
print("STEP 37 & STEP 38 COMPLETED. ALL RESULTS SAVED IN:", RESULTS_ROOT.resolve())
print("=" * 95)
