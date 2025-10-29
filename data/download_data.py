"""Script to download and prepare Flickr8k dataset."""

import os
import zipfile
import urllib.request
from pathlib import Path
from tqdm import tqdm


class DownloadProgressBar(tqdm):
    """Progress bar for downloads."""
    
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_url(url, output_path):
    """Download file from URL with progress bar."""
    with DownloadProgressBar(unit='B', unit_scale=True,
                             miniters=1, desc=url.split('/')[-1]) as t:
        urllib.request.urlretrieve(url, filename=output_path,
                                   reporthook=t.update_to)


def download_flickr8k():
    """Download Flickr8k dataset."""
    
    data_dir = Path(__file__).parent / "Flickr8k"
    data_dir.mkdir(exist_ok=True)
    
    print("=" * 60)
    print("Flickr8k Dataset Download Instructions")
    print("=" * 60)
    print("\nDue to licensing, Flickr8k must be downloaded manually:")
    print("\n1. Visit: https://www.kaggle.com/datasets/adityajn105/flickr8k")
    print("2. Download the dataset (requires Kaggle account)")
    print("3. Extract the contents to:", data_dir.absolute())
    print("\nExpected structure:")
    print(f"  {data_dir}/")
    print(f"    ├── Images/")
    print(f"    │   ├── 1000268201_693b08cb0e.jpg")
    print(f"    │   ├── ...")
    print(f"    └── captions.txt")
    print("\n" + "=" * 60)
    
    # Alternative: If you have direct access link
    # Uncomment and modify the following if you have a direct download link
    """
    images_url = "YOUR_IMAGES_URL"
    captions_url = "YOUR_CAPTIONS_URL"
    
    images_zip = data_dir / "Images.zip"
    captions_file = data_dir / "captions.txt"
    
    if not images_zip.exists():
        print("Downloading images...")
        download_url(images_url, images_zip)
        
        print("Extracting images...")
        with zipfile.ZipFile(images_zip, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
    
    if not captions_file.exists():
        print("Downloading captions...")
        download_url(captions_url, captions_file)
    
    print("Dataset downloaded successfully!")
    """
    
    # Verify dataset
    images_dir = data_dir / "Images"
    captions_file = data_dir / "captions.txt"
    
    if images_dir.exists() and captions_file.exists():
        num_images = len(list(images_dir.glob("*.jpg")))
        print(f"\n✓ Dataset verified: {num_images} images found")
        return True
    else:
        print("\n✗ Dataset not found. Please download manually.")
        return False


if __name__ == "__main__":
    download_flickr8k()