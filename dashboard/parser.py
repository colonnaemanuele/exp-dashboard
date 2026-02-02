import re
import pandas as pd

class LogParser:
    def __init__(self, log_path):
        self.log_path = log_path
        self.config = {}
        self.train_history = []
        self.val_history = []
        self.status = "Unknown"
        self.error_msg = None
        self._parse()

    def _parse(self):
        try:
            with open(self.log_path, 'r') as f:
                lines = f.readlines()

            for line in lines:
                line = line.strip()
                
                # 1. Parsing Config (cfg.xxx : yyy)
                cfg_match = re.search(r'cfg\.([\w\.]+)\s+:\s+(.*)', line)
                if cfg_match:
                    self.config[cfg_match.group(1)] = cfg_match.group(2)

                # 2. Parsing Training Metrics
                # Pattern: Epoch 3 [TRAIN] loss: 64.4 | diff: 0.2 ...
                train_match = re.search(r'Epoch (\d+) \[TRAIN\] (.*)', line)
                if train_match:
                    epoch = int(train_match.group(1))
                    metrics = self._parse_metrics_str(train_match.group(2))
                    metrics['epoch'] = epoch
                    self.train_history.append(metrics)
                    self.status = "Running 🟡"

                # 3. Parsing Validation Metrics
                # Pattern: Epoch 19 [VAL] loss: 1.6 | mpjpe: 1.5 ...
                val_match = re.search(r'Epoch (\d+) \[VAL\] (.*)', line)
                if val_match:
                    epoch = int(val_match.group(1))
                    metrics = self._parse_metrics_str(val_match.group(2))
                    metrics['epoch'] = epoch
                    self.val_history.append(metrics)

                # 4. Status Check
                if "Error" in line or "Traceback" in line:
                    self.status = "Crashed 🔴"
                    self.error_msg = line
                elif "Finished" in line or "Completed" in line:
                    self.status = "Completed 🟢"

        except Exception as e:
            self.status = "Read Error"
            self.error_msg = str(e)

    def _parse_metrics_str(self, text):
        """Converte 'loss: 0.5 | acc: 0.9' in {'loss': 0.5, 'acc': 0.9}"""
        data = {}
        parts = text.split('|')
        for part in parts:
            if ':' in part:
                k, v = part.split(':', 1)
                k = k.strip().lower() # Normalizza chiavi in minuscolo
                v = v.strip()
                try:
                    data[k] = float(v)
                except ValueError:
                    continue
        return data

    def get_df(self, split='train'):
        data = self.train_history if split == 'train' else self.val_history
        if not data: return pd.DataFrame()
        df = pd.DataFrame(data).set_index('epoch')
        return df