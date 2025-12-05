#!/usr/bin/env python3
"""
Runner for the Piper-TTS Trainer
Reads the parameters from training.json and constructs the appropriate
piper.train fit command to start the training process.
"""

import json
import os
import re
import shutil
import signal
import subprocess
import sys

from pathlib import Path

def load_json_file(path):
   """Load a JSON file and return parsed content."""
   with open(path, "r", encoding="utf-8") as f:
      return json.load(f)
   

def load_paths(paths_path="paths.json"):
   """Load paths.json which must contain a 'work' key pointing to the directory with voices.json.

   Raises FileNotFoundError if the file does not exist, KeyError if 'work' is missing.
   """
   p = Path(paths_path)
   if not p.exists():
      raise FileNotFoundError(f"paths.json not found at: {p}")
   data = load_json_file(paths_path)
   if "work" not in data:
      raise KeyError(f"'work' key not found in {paths_path}")
   return data


def load_voices_from_paths(paths):
   """Given the parsed paths dict, return the parsed voices.json content.

   Expects a 'work' key that points to the directory containing `voices.json`.
   """
   work_dir = Path(paths["work"])
   if not work_dir.exists():
      raise FileNotFoundError(f"work directory not found: {work_dir}")
   voices_path = work_dir / "voices.json"
   if not voices_path.exists():
      raise FileNotFoundError(f"voices.json not found at: {voices_path}")
   return load_json_file(voices_path)


def construct_dataset_paths(paths, voice_name):
   """Construct filesystem paths for the given voice_name based on paths['work']. Returns dict of Path objects."""
   work_dir = Path(paths["work"]).expanduser()
   base = work_dir / voice_name

   work_paths = {
      "base": base,
      "csv": base / "dataset" / "metadata.csv",
      "audio_dir": base / "dataset" / "wav",
      "cache_dir": base / "cache" / "dir",
      "config_path": base / "config.json",
      "ckpt_dir": base / "ckpt",
      "lightning_logs": Path("./lightning_logs"),
   }

   if not work_paths["csv"].exists():
      FileNotFoundError(f"Missing metadata CSV: {work_paths['csv']}")
   if not work_paths["audio_dir"].exists() or not any(work_paths["audio_dir"].iterdir()):
      FileNotFoundError(f"Missing or empty audio directory: {work_paths['audio_dir']}")

   return work_paths


def copy_and_rename_file(work_paths, voice_name):
   """
   Copy a file and rename it based on the epoch found in the filename.

   Args:
      original_file (str): Path to the source file.
      destination_folder (str): Destination folder where the file will be copied.
      voice_name (str): Voice name
   """
   # placeholder for the destination checkpoint path (set when a checkpoint is found)
   destination_path_ckpt = None
   epochs = -1

   logs_dir = work_paths["lightning_logs"]
   
   if not Path(logs_dir).exists():
      print(f"{logs_dir} directory does not exist; no event files copied.")

   # Ensure destination exists
   dest_folder_ckpt = work_paths["ckpt_dir"]
   dest_folder_ckpt.mkdir(parents=True, exist_ok=True)

   # Find the latest checkpoint file (if any)
   pattern = re.compile(r"epoch=(\d+).*\.ckpt")
   original_file = find_highest_epoch_file(logs_dir,pattern)

   if original_file is not None:
      # Extract the epoch number from the filename using a regex like 'epoch=123'
      match_epoch = re.search(pattern, original_file)
      if match_epoch:
         epochs = match_epoch.group(1)
         # Build the new filename using the extracted epoch
         new_filename_ckpt = f"{voice_name}.{epochs}.ckpt"

         # Compose full source and destination paths
         source_path = original_file
         destination_path_ckpt = os.path.join(dest_folder_ckpt, new_filename_ckpt)

         # Copy the source file to the destination and rename it
         try:
            shutil.copy(source_path, destination_path_ckpt)
            print(f"Copied and renamed file to: {destination_path_ckpt}")
         except Exception as e:
            raise ValueError(f"Failed to copy checkpoint file: {e}")
      else:
         # Inform the user if no epoch pattern was found in the filename
         print("No epoch found in checkpoint filename.")

      # Copy all events.* files from lightning_logs to the destination folder
      dest_folder_events = work_paths["base"] / "lightning_logs"

      # Ensure destination exists
      dest_folder_events.mkdir(parents=True, exist_ok=True)
      
      # Search recursively for event files (covers nested runs)
      for event_file in logs_dir.rglob("events.out.tfevents.*"):
         new_filename_events = f"events.out.tfevents.{voice_name}.{epochs}"
         dest_event = os.path.join(dest_folder_events, new_filename_events)
         if not Path(dest_event).exists():
            try:
               shutil.copy(event_file, dest_event)
               print(f"Copied event file to: {dest_event}")
            except Exception as e:
               raise ValueError(f"Failed to copy event file {event_file}: {e}")
         else:
            print(f"Event file already exists, skipping: {dest_event}")
         
      
      # remove all files in lightning_logs to save space   
      for dir_act in os.listdir(logs_dir):
         dir_path = os.path.join(logs_dir, dir_act)
         # Prüfen, ob es ein Ordner ist
         if os.path.isdir(dir_path):
            shutil.rmtree(dir_path)  # Löscht den gesamten Unterordner inkl. Inhalt
            print(f"Directory was deleted: {dir_path}")

      # create the onnx model file (only if we have a checkpoint)
      onnx_path = Path(f"./voices/{voice_name}.{epochs}.onnx")
      onnx_command = [sys.executable, "-m", "piper.train.export_onnx"]
      onnx_command.extend(["--checkpoint", str(destination_path_ckpt)])
      onnx_command.extend(["--output-file", str(onnx_path)])
      print("\nCreating the onnx model file...\n")
      proc = subprocess.Popen(onnx_command)
      proc.wait()
   else:
      FileNotFoundError(f"No checkpoint file found in {logs_dir}")


def find_highest_epoch_file(root_dir,pattern):
   epoch_num = -1
   highest_epoch = -1
   best_file_path = None

   # Walk through all subdirectories to find matching files
   for dirpath, _, filenames in os.walk(root_dir):
      for filename in filenames:
         match = pattern.match(filename)
         if match:
            epoch_num = int(match.group(1))
            if epoch_num > highest_epoch:
               highest_epoch = epoch_num
               best_file_path = os.path.join(dirpath, filename)

   return best_file_path


def build_training_command(config, work_paths, voice_name):
   """
   Creates the piper.train fit command based on the configuration.
   
   Args:
      config: JSON configuration file
   
   Returns:
      command: List of command line arguments for subprocess
   """
   command = [sys.executable, "-m", "piper.train", "fit"]

   # minimal command parameters
   command.extend(["--data.voice_name", voice_name])

   # use prepared work_paths (Path objects)
   csv_path = str(work_paths["csv"])
   audio_dir = str(work_paths["audio_dir"])
   command.extend(["--data.csv_path", csv_path])
   command.extend(["--data.audio_dir", audio_dir])

   # Espeak Voice: derive language from voice name prefix (e.g. 'de-...')
   espeak_lang = voice_name.partition("-")[0]
   command.extend(["--data.espeak_voice", espeak_lang])

   # Cache and Config paths
   command.extend(["--data.cache_dir", str(work_paths["cache_dir"])])
   command.extend(["--data.config_path", str(work_paths["config_path"])])

   # Data-Parameter
   if "data" in config:
      data = config["data"]

      if "batch_size" in data:
         command.extend(["--data.batch_size", str(data["batch_size"])])

      if "num_workers" in data:
         command.extend(["--data.num_workers", str(data["num_workers"])])

   # Model-Parameter
   if "model" in config:
      model = config["model"]
       
      if "sample_rate" in model:
         command.append("--model.sample_rate")
         command.append(str(model["sample_rate"]))
        
      if "learning_rate" in model:
         command.append("--model.learning_rate")
         command.append(str(model["learning_rate"]))
       
      if "learning_rate_d" in model:
         command.append("--model.learning_rate_d")
         command.append(str(model["learning_rate_d"]))
    
   # Trainer-Parameter
   if "trainer" in config:
      trainer = config["trainer"]
        
      if "check_val_every_n_epoch" in trainer:
         command.append("--trainer.check_val_every_n_epoch")
         command.append(str(trainer["check_val_every_n_epoch"]))
        
      if "enable_progress_bar" in trainer:
         val = "true" if trainer["enable_progress_bar"] else "false"
         command.append("--trainer.enable_progress_bar")
         command.append(val)
        
      if "log_every_n_steps" in trainer:
         command.append("--trainer.log_every_n_steps")
         command.append(str(trainer["log_every_n_steps"]))
        
      if "precision" in trainer:
         command.append("--trainer.precision")
         command.append(str(trainer["precision"]))
    
   return command


def run_training(dataset_key, dry_run=False):
   """
   Run training based on the configuration.

   Args:
      dataset_key: Dataset key from voices.json
      dry_run: If True, only show the command and do not execute it
   """
   try:
      # load paths.json and then voices.json from the 'work' directory
      paths = load_paths()
      voices_config = load_voices_from_paths(paths)

      # voices_config must be a mapping of dataset_key -> config
      if not isinstance(voices_config, dict):
         raise ValueError( "voices.json must be a JSON object mapping dataset keys to configs (e.g. {\"dataset\": {...}}).")

      if dataset_key not in voices_config:
         raise KeyError(f"dataset '{dataset_key}' not found in voices.json. Available keys: {', '.join(voices_config.keys())}")

      selected_config = voices_config[dataset_key]
      voice_name = dataset_key

      # construct dataset filesystem paths and validate
      work_paths = construct_dataset_paths(paths, voice_name)

      command_origin = build_training_command(selected_config, work_paths, voice_name)

      epochs_list = [None]
      if "trainer" in selected_config:
         trainer = selected_config["trainer"]
         if "max_epochs" in trainer:
            epochs_list = trainer["max_epochs"]

      # The for-loop shall be below to allow modification of max_epochs if specified
      for epoch in epochs_list:
         command = command_origin.copy()

         if "max_epochs" in trainer:
            command.append("--trainer.max_epochs")
            command.append(str(epoch))

         ckpt_dir = str(work_paths["ckpt_dir"])
         pattern = re.compile(rf"{voice_name}.(\d+).*\.ckpt")
         ckpt = find_highest_epoch_file(ckpt_dir,pattern)
         if ckpt is not None:
            command.append("--ckpt_path")
            command.append(str(ckpt))
      
         print("=" * 100)
         print("Training command:")
         print(" ".join(command))
         print("=" * 100)
         
         if dry_run:
            print("\n[DRY RUN] Command would be executed (not actually run).\n")
            return_code = 0
         else:
            # Start the process
            print("\nStarting training...\n")
            proc = subprocess.Popen(command)
            return_code = proc.wait()
            
            if return_code == 0:
               print("\n" + "=" * 100)
               print("Training completed successfully!")
               print("=" * 100)

               copy_and_rename_file(work_paths, voice_name)
            else:
               print("\n" + "=" * 100)
               print(f"Training finished with exit code {return_code}.")
               print("=" * 100)
            
      return return_code
      
    
   except json.JSONDecodeError as e:
      print(f"Error parsing JSON file: {e}")
      return 1
   except Exception as e:
      print(f"Error: {e}")
      return 1
   

if __name__ == "__main__":
   import argparse
    
   parser = argparse.ArgumentParser(
      description="Starts the Piper TTS training based on a JSON configuration."
   )
   parser.add_argument(
      "--dataset",
      required=True,
      help="Dataset key in voices.json (e.g. de-markus_high-ham). This argument is required."
   )
   parser.add_argument(
      "--dry-run",
      action="store_true",
      help="Show the command without executing it"
   )
    
   args = parser.parse_args()
   
   exit_code = run_training(args.dataset, args.dry_run)
   sys.exit(exit_code)
