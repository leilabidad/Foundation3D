import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
import SimpleITK as sitk

def reorient_to_standard(img, target_orient='RAS'):
    orienter = sitk.DICOMOrientImageFilter()
    orienter.SetDesiredCoordinateOrientation(target_orient)
    return orienter.Execute(img)

def resample_to_spacing(img, out_spacing=(2.0,2.0,2.0)):
    original_spacing = img.GetSpacing()
    original_size = img.GetSize()
    out_size = [int(round(osz * ospc / nspc)) for osz,ospc,nspc in zip(original_size, original_spacing, out_spacing)]
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(out_spacing)
    resampler.SetSize(out_size)
    resampler.SetOutputDirection(img.GetDirection())
    resampler.SetOutputOrigin(img.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetInterpolator(sitk.sitkLinear)
    return resampler.Execute(img)

def crop_or_pad(img, target_size=(128,128,128)):
    size = img.GetSize()
    diff = [t - s for t,s in zip(target_size,size)]
    pad_lower = [max(d//2,0) for d in diff]
    pad_upper = [max(d - d//2,0) for d in diff]
    if any(p>0 for p in pad_lower+pad_upper):
        img = sitk.ConstantPad(img,pad_lower,pad_upper,0)
    crop_lower = [-min(d//2,0) for d in diff]
    crop_upper = [-min(d - d//2,0) for d in diff]
    if any(c>0 for c in crop_lower+crop_upper):
        start_index = crop_lower
        size = [s - c - cu for s,c,cu in zip(img.GetSize(),crop_lower,crop_upper)]
        roi_filter = sitk.RegionOfInterestImageFilter()
        roi_filter.SetIndex(start_index)
        roi_filter.SetSize(size)
        img = roi_filter.Execute(img)
    return img

def get_foreground_mask(img, threshold=0.01):
    arr = sitk.GetArrayFromImage(img)
    mask_array = arr > (threshold * arr.max())
    mask_img = sitk.GetImageFromArray(mask_array.astype(np.uint8))
    mask_img.CopyInformation(img)
    return mask_img

def normalize_intensity(img, mask):
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    mask_arr = sitk.GetArrayFromImage(mask)>0
    foreground_vals = arr[mask_arr]
    min_intensity = foreground_vals.min()
    max_intensity = foreground_vals.max()
    norm_arr = (arr - min_intensity)/(max_intensity - min_intensity + 1e-8)
    norm_arr[~mask_arr]=0.0
    norm_img = sitk.GetImageFromArray(norm_arr)
    norm_img.CopyInformation(img)
    return norm_img

def load_mri(path):
    img = sitk.ReadImage(path)
    img = reorient_to_standard(img)
    img = resample_to_spacing(img)
    img = crop_or_pad(img)
    mask = get_foreground_mask(img)
    img = normalize_intensity(img, mask)
    img = sitk.GetArrayFromImage(img).astype(np.float32)
    img = np.expand_dims(img, axis=0)
    return img

class MRIDataset(Dataset):
    def __init__(self, dataset_dir):
        self.files = sorted(glob.glob(os.path.join(dataset_dir,"*.nii*")))
    def __len__(self):
        return len(self.files)
    def __getitem__(self, idx):
        path = self.files[idx]
        img = load_mri(path)
        return torch.tensor(img)
