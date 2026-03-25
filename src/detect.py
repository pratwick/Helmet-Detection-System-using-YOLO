import os # For file path operations
import argparse # For command-line argument parsing
import random # For random sampling of predictions
import cv2 # For image processing and saving overlays 
from ultralytics import YOLO # For YOLOv8 inference
from utils import ensure_dir, bundle_light_inference # Utility functions for directory management and bundling inference results


# Method to run inference and save prediction overlays + light bundle
def run_inference(weights, source, n_samples=10):
    """
    Run inference with YOLOv8, save prediction overlays + light bundle.
    """
    # Load model
    model = YOLO(weights)
    
    # Run predictions with YOLO defaults (runs/detect/exp, exp2, …)
    preds = model.predict(
        source=source, # Folder with test images
        save=True, # Save predictions as images with boxes in YOLO default runs/detect/exp... folders
        project="runs/detect",   # YOLO default root
        name="exp", # YOLO default subfolder, will auto-increment to exp2, exp3, etc. if it already exists      
        imgsz=640, # Default image size for inference
        exist_ok=False, # Don't overwrite existing runs, create new exp folders
        conf=0.25 # Confidence threshold for predictions
    )

    # The actual YOLO run dir (e.g. runs/detect/exp3)
    run_dir = preds[0].save_dir # Get the directory where predictions are saved (e.g. runs/detect/exp3)
    run_name = os.path.basename(run_dir)   # e.g. exp3

    # Save random overlays
    # Overlay means drawing something on top of an image.
    # Overlay = Original image + detection boxes + labels
    # Original image: The input image from the test set (e.g. img1.jpg), Overlay image: The original image with predicted boxes drawn on it (e.g. img1_overlay.jpg)
    # Create a subfolder for overlays inside the run directory (e.g. runs/detect/exp3/pred_overlays)
    # overlays means the original image with predicted boxes drawn on it, saved as JPEGs for easy viewing (e.g. img1_overlay.jpg)
    overlay_dir = os.path.join(run_dir, "pred_overlays")
    ensure_dir(overlay_dir) # Create the overlay directory if it doesn't exist

    # Randomly sample n_samples predictions to save as overlays (if there are fewer than n_samples predictions, save them all)
    sampled_preds = random.sample(preds, min(n_samples, len(preds)))
    # For each sampled prediction, get the image with predicted boxes drawn on it (pred.plot()) and save it as a JPEG in the overlay directory with a name like img1_overlay.jpg
    for pred in sampled_preds:
        img_overlay = pred.plot() # Takes orignal image, Draws prediction resuls on it, Returns new image.
        # Gets original file name, Removes extension (.jpg), Adds _overlay.jpg
        out_name = os.path.splitext(os.path.basename(pred.path))[0] + "_overlay.jpg"
        # Saves the new image, Inside overlay_dir folder, with the new name (e.g. img1_overlay.jpg)
        cv2.imwrite(os.path.join(overlay_dir, out_name), img_overlay) # Save the overlay image as a JPEG in the overlay directory

    # Print how many overlays were saved and where
    print(f"{len(sampled_preds)} overlays saved to {overlay_dir}")

    # Package into a light bundle
    # Bundle the overlay_dir and the run_dir (which contains the full YOLO predictions) into a zip file for easy sharing and evaluation. The bundle will be saved in a new directory called Light_Bundles with a name like exp3_bundle.zip
    # overlay_dir → images with detection boxes
    # train_results_dir → full YOLO prediction results (e.g. runs/detect/exp3)
    # weights → the weights used for inference (e.g. model/yolov8/best.pt)
    # run_name → the name of the current run (e.g. exp3), used for naming the bundle zip file
    bundle_light_inference(weights, overlay_dir, train_results_dir, run_name, output_dir = "Light_Bundles")

# Main method to parse command-line arguments and call the run_inference function
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="model/yolov11/best.pt", help="Path to weights")
    parser.add_argument("--source", type=str, default="data/images/test", help="Folder with test images")
    parser.add_argument("--n_samples", type=int, default=10, help="Number of overlays to save")
    args = parser.parse_args()

    run_inference(
        weights=args.weights,
        source=args.source,
        n_samples=args.n_samples
    )