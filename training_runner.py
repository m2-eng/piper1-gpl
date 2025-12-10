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
   ckpt_file = find_highest_ckpt_file(logs_dir,pattern)

   if ckpt_file is not None:
      # Extract the epoch number from the filename using a regex like 'epoch=123'
      match_epoch = re.search(pattern, ckpt_file)
      epochs = match_epoch.group(1)
      # Compose full source and destination paths
      destination_path_ckpt = os.path.join(dest_folder_ckpt, f"{voice_name}.{epochs}.ckpt")
      # Copy the source file to the destination and rename it
      copy_overwrite_file(ckpt_file, destination_path_ckpt, overwrite=False)

      # event file copying ---------------------------------------------------
      # Copy all events.* files from lightning_logs to the destination folder
      dest_folder_events = work_paths["base"] / "lightning_logs" / f"epoch.{epochs}"
      # Ensure destination exists
      dest_folder_events.mkdir(parents=True, exist_ok=True)
      # Search recursively for event files (covers nested runs)
      for event_file in logs_dir.rglob("events.out.tfevents.*"):
         new_filename_events = f"events.out.tfevents.{voice_name}.{epochs}"
         dest_event = os.path.join(dest_folder_events, new_filename_events)
         copy_overwrite_file(event_file, dest_event, overwrite=False)
      
      # Cleanup of the lightning_logs directory ------------------------------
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


def copy_overwrite_file(src, dest, overwrite=False):
   file_exists = Path(dest).exists()
   if not file_exists and overwrite:
      try:
         shutil.copy(src, dest)
         print(f"Copied file to: {dest}")
      except Exception as e:
         raise ValueError(f"Failed to copy file {src}: {e}")
   else:
      if file_exists:
         print(f"File already exists, skipping: {dest}")
      else:
         print(f"Overwrite not enabled, skipping copy of: {src}")


def find_highest_ckpt_file(root_dir,pattern):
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


def build_training_command(config):
   """
   Creates the piper.train fit command based on the configuration.
   """
   command = [sys.executable, "-m", "piper.train", "fit"]

   # Data-Parameter
   if "data" in config:
      data = config["data"]
      command_append_list(command, "--data.voice_name", data)

      command_append_list(command, "--data.audio_dir", data)
      command_append_list(command, "--data.batch_size", data)
      command_append_list(command, "--data.cache_dir", data)
      command_append_list(command, "--data.config_path", data)
      command_append_list(command, "--data.csv_path", data)
      command_append_list(command, "--data.espeak_voice", data)
      command_append_list(command, "--data.num_workers", data)

   # Model-Parameter
   if "model" in config:
      model = config["model"]
      command_append_list(command, "--model.learning_rate", model)
      command_append_list(command, "--model.learning_rate_d", model)
      command_append_list(command, "--model.sample_rate", model)
    
   # Trainer-Parameter
   if "trainer" in config:
      trainer = config["trainer"]
      command_append_list(command, "--trainer.check_val_every_n_epoch", trainer)
      command_append_list(command, "--trainer.enable_progress_bar", trainer)
      command_append_list(command, "--trainer.log_every_n_steps", trainer)
      command_append_list(command, "--trainer.max_epochs", trainer)
      command_append_list(command, "--trainer.precision", trainer)

   command_append_list(command, "--ckpt_path", config)
   
   return command


def command_append_list(command, key, values):
   """Append value to the command list for a given key."""
   subkey = key.split(".")[-1]
   if subkey in values:
      command.append(key)
      command.append(str(values[subkey]))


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
      if "data" not in selected_config:
         selected_config["data"] = {}
      selected_config["data"]["espeak_voice"] = voice_name.partition("-")[0]

      # construct dataset filesystem paths and validate
      work_paths = construct_dataset_paths(paths, voice_name)

      selected_config["data"]["config_path"] = str(work_paths["config_path"])
      selected_config["data"]["cache_dir"] = str(work_paths["cache_dir"])
      selected_config["data"]["csv_path"] = str(work_paths["csv"])
      selected_config["data"]["audio_dir"] = str(work_paths["audio_dir"])

      # The for-loop shall be below to allow modification of max_epochs if specified
      epochs_list = [None]
      if "trainer" in selected_config:
         trainer = selected_config["trainer"]
         if "max_epochs" in trainer:
            epochs_list = trainer["max_epochs"]
            if epochs_list is not list:
               epochs_list = [epochs_list]

      for epoch in epochs_list:
         # set the current epoch in the config
         if "trainer" not in selected_config:
            selected_config["trainer"] = {}
         if epoch is not None:
            selected_config["trainer"]["max_epochs"] = epoch

         # set the ckpt_path if a checkpoint exists
         ckpt_dir = str(work_paths["ckpt_dir"])
         pattern = re.compile(rf"{voice_name}.(\d+).*\.ckpt")
         ckpt = find_highest_ckpt_file(ckpt_dir,pattern)
         if ckpt is not None:
            selected_config["ckpt_path"] = str(ckpt)
      
         command = build_training_command(selected_config)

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
