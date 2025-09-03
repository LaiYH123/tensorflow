"""
Cleanup script to remove unused original dataset
"""

import os
import shutil
import sys

def cleanup_original_dataset():
    """
    Remove the original tmtLeaf_dataset folder to free up space
    """
    original_path = "tmtLeaf_dataset"
    
    if os.path.exists(original_path):
        try:
            print(f"Deleting original dataset: {original_path}")
            print("This may take a moment...")
            
            # Calculate size before deletion
            total_size = 0
            for dirpath, dirnames, filenames in os.walk(original_path):
                for f in filenames:
                    fp = os.path.join(dirpath, f)
                    if os.path.exists(fp):
                        total_size += os.path.getsize(fp)
            
            size_mb = total_size / (1024 * 1024)
            print(f"Original dataset size: {size_mb:.1f} MB")
            
            # Delete the folder
            shutil.rmtree(original_path)
            
            print("✅ Original dataset deleted successfully!")
            print(f"💾 Freed up {size_mb:.1f} MB of disk space")
            print("\n📁 Your organized data is still available in:")
            print("   - data/train/ (10,000 training images)")
            print("   - data/test/ (984 test images)")
            
        except Exception as e:
            print(f"❌ Error deleting dataset: {str(e)}")
            print("You may need to delete it manually or wait for the main process to finish")
    else:
        print("Original dataset folder not found - already deleted or moved")

if __name__ == "__main__":
    cleanup_original_dataset()
