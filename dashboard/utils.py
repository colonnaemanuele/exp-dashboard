import os
import streamlit as st
import glob
import re
import ast
import time

def get_local_wandb_runs():
    """Legge le run di WandB dalla cartella locale ./wandb"""
    runs = []
    # Supporta sia wandb/ che wandb/wandb/ (capita con docker o setup strani)
    possible_paths = [
        os.path.join(st.session_state.root_dir, "wandb"),
        os.path.join(st.session_state.root_dir, "wandb", "wandb")
    ]
    
    wandb_dir = None
    for p in possible_paths:
        if os.path.exists(p) and glob.glob(os.path.join(p, "run-*")):
            wandb_dir = p
            break
            
    if not wandb_dir: 
        print("WandB directory not found.")
        return []

    for run_folder in glob.glob(os.path.join(wandb_dir, "run-*")):
        try:
            output_log_path = os.path.join(run_folder, "files", "output.log")
            
            run_data = {
                "id": os.path.basename(run_folder),
                "name": None,
                "status": None,
                "loss": None,
                "accuracy": None
            }
            
            # Leggi tutto da output.log
            if os.path.exists(output_log_path):
                with open(output_log_path, 'r') as f:
                    log_content = f.read()
                    
                    # Estrai il nome della run dal cfg loggato
                    # Pattern: cfg.logging.wandb.name : <name>
                    name_match = re.search(r'cfg\.logging\.wandb\.name\s*:\s*(.+)', log_content)
                    if name_match:
                        run_data["name"] = name_match.group(1).strip()
                    else:
                        # Fallback: cerca altri pattern comuni
                        name_match = re.search(r'cfg\.wandb_name\s*:\s*(.+)', log_content)
                        if name_match:
                            run_data["name"] = name_match.group(1).strip()
                    
                    # Cerca patterns per status
                    if "completed" in log_content.lower() or "finished" in log_content.lower():
                        run_data["status"] = "Completed"
                    elif "error" in log_content.lower() or "failed" in log_content.lower() or "traceback" in log_content.lower():
                        run_data["status"] = "Failed"
                    else:
                        # Check if log was modified recently (within last 5 minutes)
                        log_mtime = os.path.getmtime(output_log_path)
                        current_time = time.time()
                        time_diff_minutes = (current_time - log_mtime) / 60
                        
                        if time_diff_minutes < 5:
                            run_data["status"] = "Running"
                        else:
                            run_data["status"] = "Finished"  # Assume finished if no activity
                    
                    
                    # Cerca patterns per loss (prende l'ultimo valore trovato)
                    loss_matches = re.findall(r'loss[:\s=]+(\d+\.?\d*)', log_content, re.IGNORECASE)
                    if loss_matches:
                        run_data["loss"] = float(loss_matches[-1])
                    
                    # Cerca patterns per accuracy/score (prende l'ultimo valore trovato)
                    acc_matches = re.findall(r'(?:score|acc|accuracy)[:\s=]+(\d+\.?\d*)', log_content, re.IGNORECASE)
                    if acc_matches:
                        run_data["accuracy"] = float(acc_matches[-1])
            
            # Aggiungi solo se abbiamo almeno nome e status o qualche metrica
            if run_data["name"] is not None:
                runs.append(run_data)
                                                
        except Exception as e:
            print(f"Error processing {run_folder}: {e}")
            continue
            
    return runs

def extract_code_vars(exp_dir):
    """Estrae variabili dai file python nella cartella"""
    vars_found = {}
    for py_file in glob.glob(os.path.join(exp_dir, "*.py")):
        try:
            with open(py_file, 'r') as f:
                tree = ast.parse(f.read())
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and isinstance(node.value, (ast.Constant, ast.Num, ast.Str)):
                            vars_found[target.id] = node.value.value
        except Exception:
            pass
    return vars_found