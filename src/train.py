import os # for file path manipulations
import argparse # for command-line argument parsing
import shutil # for copying files
from ultralytics import YOLO # for YOLOv8 training
from utils import ensure_dir, plot_training_curves # utility functions for directory management and plotting

# method for training the model
def train(data_yaml, epochs=50, img_size=640, weights="yolov8s.pt"):
    """
    Train YOLOv8 on the helmet dataset.
    Saves: weights, results.csv, plots.
    Also copies best.pt into model/yolov8/.
    """

   
    # Load model
    model = YOLO(weights)

    # Train the model
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch_size = 16,
        amp = True,
        patience = 15,
        imgsz=img_size,
        exist_ok=False
    )
    # Get the directory where results are saved
    exp_dir = results[0].save_dir  # e.g. train/helmet_yolov8/exp
    print(f" Training complete. Results saved to {exp_dir}")

    # Plot training curves from results.csv
    results_csv = os.path.join(exp_dir, "results.csv")
    plot_training_curves(results_csv, exp_dir) # Save plots in the same directory as results.csv

    # Copy best weights to model/yolov8/
    best_weight = os.path.join(exp_dir, "weights", "best.pt") # e.g. train/helmet_yolov8/exp/weights/best.pt
    target_dir = "model/yolov8" # Directory to copy best.pt to
    ensure_dir(target_dir) # Create target directory if it doesn't exist
    if os.path.exists(best_weight): # Check if best.pt exists before copying
        shutil.copy(best_weight, os.path.join(target_dir, "best.pt")) # Copy best.pt to target directory
        print(f" Best weights copied to {target_dir}/best.pt")
    else:
        print(" Warning: best.pt not found, copy skipped.")

    return exp_dir # Return the directory where results are saved for further use (e.g. evaluation)


# main method to parse command-line arguments and call the train function
if __name__ == "__main__":
    # Command-line arguments for training configuration
    parser = argparse.ArgumentParser() # Argument parser for training configuration
    parser.add_argument("--data", type=str, default="data/data.yaml", help="Path to dataset YAML") # Argument for dataset YAML file path
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--img", type=int, default=640, help="Image size for training")
    parser.add_argument("--weights", type=str, default="yolov8s.pt", help="Pretrained weights")
    args = parser.parse_args() # Parse command-line arguments, and args will be available as args.data, args.epochs, etc.

    # Call the train function with parsed arguments
    train(
        data_yaml=args.data,
        epochs=args.epochs,
        img_size=args.img,
        weights=args.weights,
        project_dir="train/helmet_yolov8"
    )
