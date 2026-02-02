import streamlit as st
import os
import glob
import pandas as pd
import time

from parser import LogParser
from utils import extract_code_vars, get_local_wandb_runs

# --- CONFIGURAZIONE ---
st.set_page_config(page_title="Exp Dashboard", layout="wide", page_icon="🧪")

# Inizializzazione Session State per i Path
if 'root_dir' not in st.session_state:
    st.session_state.root_dir = os.getcwd()
if 'work_dir' not in st.session_state:
    st.session_state.work_dir = os.path.join(st.session_state.root_dir, "work_dir")
if 'wandb_dir' not in st.session_state:
    st.session_state.wandb_dir = os.path.join(st.session_state.root_dir, "wandb")

# --- FUNZIONI HELPER UI ---
def get_status_emoji(status_raw):
    """Restituisce il pallino colorato in base allo stato"""
    s = (str(status_raw) or "").lower()
    if "finish" in s or "complete" in s:
        return "🟢 Finished"
    if "run" in s or "ongoing" in s or "in progress" in s:
        return "🟡 Running"
    if "fail" in s or "crash" in s or "error" in s:
        return "🔴 Failed"
    return "⚪ Unknown"

def get_local_experiments(base_path):
    """Scansiona la cartella locale e normalizza l'output usando LogParser"""
    exps = []
    if not os.path.exists(base_path):
        return exps

    dirs = [d for d in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, d))]
    
    for d in dirs:
        exp_path = os.path.join(base_path, d)
        log_files = glob.glob(os.path.join(exp_path, "logs", "*.log"))
        
        # Default data structure
        exp_data = {
            "id": d,
            "name": d,
            "path": exp_path,
            "status": "Local",
            "loss": None,
            "accuracy": None,
            "metrics": {},
            "source": "Local"
        }

        # Se ci sono log, usiamo il parser per avere dati freschi
        if log_files:
            latest = max(log_files, key=os.path.getctime)
            try:
                p = LogParser(latest)
                exp_data["status"] = p.status
                
                # Prende l'ultima loss di train disponibile
                if p.train_history:
                    last_train = p.train_history[-1]
                    exp_data["loss"] = last_train.get("loss")
                
                # Prende le metriche di validazione per la tabella
                if p.val_history:
                    last_val = p.val_history[-1]
                    # Cerchiamo metriche comuni per la preview
                    exp_data["accuracy"] = last_val.get("acc") or last_val.get("accuracy")
                    exp_data["metrics"] = last_val # Salviamo tutto per dopo
            except:
                pass
        
        exps.append(exp_data)
    return exps

def get_wandb_experiments_normalized(wandb_root):
    """Wrapper per normalizzare l'output di utils.get_local_wandb_runs"""
    # Hack temporaneo per passare la root a utils (che usa st.session_state.root_dir solitamente)
    # Qui usiamo la logica di utils ma adattiamo i path se custom
    
    # Nota: utils.get_local_wandb_runs cerca in session_state.root_dir/wandb.
    # Per supportare il path custom, dobbiamo chiamare la logica interna o simulare.
    # Per semplicità, reimplemento una scansione rapida qui basata sulla logica di utils
    
    runs = []
    if not os.path.exists(wandb_root):
        return runs

    # Supporto per struttura wandb/ o wandb/wandb/
    search_paths = [wandb_root, os.path.join(wandb_root, "wandb")]
    target_dir = None
    for p in search_paths:
        if glob.glob(os.path.join(p, "run-*")):
            target_dir = p
            break
            
    if not target_dir: return runs

    # Usa utils solo per estrarre info grezze se necessario, ma qui replico per flessibilità
    # Scansione base cartelle run-*
    for run_folder in glob.glob(os.path.join(target_dir, "run-*")):
        try:
            folder_name = os.path.basename(run_folder)
            parts = folder_name.split("-")
            # Format tipico: run-DATETIME-ID
            run_id = parts[-1] if len(parts) > 1 else folder_name
            
            # Leggiamo output.log per status/metrics (molto basico)
            out_log = os.path.join(run_folder, "files", "output.log")
            
            status = "Finished" # Default assumption per wandb folders vecchi
            loss = None
            acc = None
            
            # Parsing "Light" per la lista
            if os.path.exists(out_log):
                with open(out_log, 'r', errors='ignore') as f:
                    content = f.read()
                    if "Error" in content or "Traceback" in content: status = "Failed"
                    elif "Running" in content: status = "Running" # Difficile da dire staticamente
            
            # Aggiungiamo alla lista normalizzata
            runs.append({
                "id": run_id,
                "name": folder_name, # Usa nome cartella come nome exp
                "path": run_folder,
                "status": status,
                "loss": None, # Wandb locale è difficile da parsare senza API, lasciamo None o implementiamo regex complessa
                "accuracy": None,
                "metrics": {},
                "source": "WandB"
            })
        except:
            continue
    return runs

# --- SIDEBAR CONFIG ---
st.sidebar.title("⚙️ Settings")

# 1. Path Settings (Customizable)
with st.sidebar.expander("📁 Paths Configuration", expanded=False):
    root_input = st.text_input("Root Dir", st.session_state.root_dir)
    work_input = st.text_input("Work Dir (Local)", st.session_state.work_dir)
    wandb_input = st.text_input("WandB Dir", st.session_state.wandb_dir)
    
    if st.button("Update Paths"):
        st.session_state.root_dir = root_input
        st.session_state.work_dir = work_input
        st.session_state.wandb_dir = wandb_input
        st.rerun()

# 2. Source Selection (Il "Filtro" delle liste)
source_mode = st.sidebar.radio("Data Source:", ["📁 Local Experiments", "🌐 WandB Runs"])

st.sidebar.divider()

# --- DATA LOADING ---
current_exps = []

if source_mode == "📁 Local Experiments":
    current_exps = get_local_experiments(st.session_state.work_dir)
else:
    # Per WandB usiamo la funzione di utils se il path è standard, o quella custom
    # Qui usiamo quella custom per coerenza con i path modificabili
    current_exps = get_wandb_experiments_normalized(st.session_state.wandb_dir)
    # Se vuota, prova fallback su utils originale (che cerca accuracy/loss meglio)
    if not current_exps and os.path.exists(st.session_state.wandb_dir):
        # Fallback rapido per popolare dati se la mia regex sopra fallisce
        raw_wandb = get_local_wandb_runs() 
        # Nota: utils usa session_state.root_dir interna, potrebbe non matchare il custom path.
        # Per ora ci affidiamo alla visualizzazione base.

# 3. Experiment Select (Solo lista selezionata)
selected_exp_name = None
if current_exps:
    # Mappa Nome -> Oggetto Dati
    exp_map = {e['name']: e for e in current_exps}
    
    # Selectbox pulita
    selected_name = st.sidebar.selectbox(
        "Select Experiment:",
        options=list(exp_map.keys()),
        index=None,
        placeholder="Choose..."
    )
    
    if selected_name:
        selected_exp_name = exp_map[selected_name]
else:
    st.sidebar.warning(f"No experiments found in {source_mode}")


# --- DASHBOARD VIEW ---
st.title("🧪 Experiment Dashboard")

# 1. Table View (Filtrata per Source)
if current_exps:
    df = pd.DataFrame(current_exps)
    
    # Applichiamo i pallini
    df["Status"] = df["status"].apply(get_status_emoji)
    
    # Colonne da mostrare
    cols = ["name", "Status", "loss", "accuracy"]
    # Rimuovi colonna accuracy se tutta vuota (spesso per Local non c'è 'accuracy' esplicita ma metriche custom)
    if df["accuracy"].isnull().all():
        cols.remove("accuracy")
        
    st.markdown(f"### {source_mode}")
    st.dataframe(
        df[cols],
        hide_index=True,
        column_config={
            "name": "Experiment Name",
            "loss": st.column_config.NumberColumn("Loss", format="%.4f"),
            "accuracy": st.column_config.NumberColumn("Acc", format="%.4f")
        }
    )
else:
    st.info("No data to display in the overview.")

st.divider()

# 2. Detail View (Logica Unificata visivamente, ma specifica nel parsing)
if selected_exp_name:
    exp = selected_exp_name # È un dizionario ora
    
    st.markdown(f"## 🔎 Analysis: `{exp['name']}`")
    st.caption(f"Path: `{exp['path']}`")
    
    # Parsing approfondito SOLO se selezionato
    if exp["source"] == "Local":
        # LOGICA LOCAL
        log_files = glob.glob(os.path.join(exp['path'], "logs", "*.log"))
        
        if log_files:
            latest_log = max(log_files, key=os.path.getctime)
            parser = LogParser(latest_log)
            
            # Badge Stato
            st.markdown(f"**Status:** {get_status_emoji(parser.status)}")
            if parser.error_msg:
                st.error(f"Error: {parser.error_msg}")
            
            # Tabs
            tab1, tab2, tab3 = st.tabs(["📈 Curves", "⚙️ Config", "📝 Logs"])
            
            with tab1:
                df_val = parser.get_df('val')
                df_train = parser.get_df('train')
                
                # --- GRIGLIA METRICHE (Grid Metrics) ---
                st.subheader("Validation Metrics")
                if not df_val.empty:
                    # Tenta di trovare metriche interessanti
                    exclude = ['epoch', 'lr']
                    metrics = [c for c in df_val.columns if c not in exclude]
                    
                    if metrics:
                        # Layout dinamico: max 4 colonne
                        cols_num = min(len(metrics), 4)
                        cols = st.columns(cols_num)
                        
                        for i, metric in enumerate(metrics[:4]): # Max 4 top metrics
                            with cols[i]:
                                last_val = df_val[metric].iloc[-1]
                                st.metric(metric.upper(), f"{last_val:.4f}")
                                st.line_chart(df_val[metric], height=150, color="#FF4B4B")
                else:
                    st.info("No validation metrics found.")
                
                st.divider()
                
                # --- GRIGLIA LOSS (Grid Loss) ---
                st.subheader("Training Loss")
                if not df_train.empty:
                    loss_cols = [c for c in df_train.columns if 'loss' in c.lower()]
                    if not loss_cols: 
                        loss_cols = [c for c in df_train.columns if c not in ['epoch', 'lr']]
                    
                    st.line_chart(df_train[loss_cols], height=350)
                else:
                    st.warning("No training data found.")

            with tab2:
                # Logica controllo codice vs config
                code_vars = extract_code_vars(exp['path'])
                log_config = parser.config
                
                if log_config:
                    st.json(log_config)
                else:
                    st.info("No config found in logs.")

            with tab3:
                with open(latest_log, 'r') as f:
                    st.text_area("Raw Log", f.read(), height=500)
        else:
            st.warning("Experiment folder found, but no logs inside.")

    elif exp["source"] == "WandB":
        # LOGICA WANDB (Dettaglio semplificato)
        st.info("ℹ️ Detailed charts are available in Local mode. WandB mode currently shows summary stats.")
        
        # Prova a recuperare qualche dato in più usando utils se possibile
        # (Qui potremmo implementare un parsing del file wandb-summary.json se esistesse)
        c1, c2, c3 = st.columns(3)
        c1.metric("Status", get_status_emoji(exp['status']))
        # Placeholder per valori se non li abbiamo parsati prima
        loss_disp = exp['loss'] if exp['loss'] else "N/A"
        c2.metric("Loss", f"{loss_disp}") 
        
        st.markdown("### Raw Output Log")
        log_path = os.path.join(exp['path'], "files", "output.log")
        if os.path.exists(log_path):
            with open(log_path, 'r', errors='replace') as f:
                st.text_area("WandB Output", f.read(), height=500)
        else:
            st.warning("No output.log found for this WandB run.")

else:
    st.info(f"👈 Select a {source_mode[:-1]} to view details.")