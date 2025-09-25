from __future__ import annotations

import argparse
import sys
import os
import math
import traceback
from dataclasses import dataclass
from typing import List, Dict, Tuple

try:
    import numpy as np
except Exception as e:
    print("Erro: numpy é necessário. Instale com `pip install numpy`.", file=sys.stderr)
    raise

try:
    import tensorflow as tf
except Exception as e:
    print("Erro: TensorFlow é necessário para carregar o modelo Keras. Instale com `pip install tensorflow`.", file=sys.stderr)
    raise

try:
    import pandas as pd
    _PANDAS_OK = True
except Exception:
    _PANDAS_OK = False

try:
    import tkinter as tk
    from tkinter import ttk, messagebox, filedialog
    _TK_OK = True
except Exception:
    _TK_OK = False

FEATURES: List[str] = [
    "GRE Score",
    "TOEFL Score",
    "University Rating",
    "SOP",
    "LOR",
    "CGPA",
    "Research",
]

RANGES = {
    "GRE Score": (260, 340, int),
    "TOEFL Score": (0, 120, int),
    "University Rating": (1, 5, int),
    "SOP": (1.0, 5.0, float),
    "LOR": (1.0, 5.0, float),
    "CGPA": (0.0, 10.0, float),
    "Research": (0, 1, int),
}

def _coerce_number(raw: str, ty):
    s = raw.strip()
    if ty is float:
        s = s.replace(",", ".")
        return float(s)
    return ty(s)

def validar_feature(nome: str, valor):
    lo, hi, ty = RANGES[nome]
    try:
        coerced = ty(valor)
    except Exception:
        raise ValueError(f"{nome}: valor '{valor}' inválido; esperado {ty.__name__}.")
    if coerced < lo or coerced > hi:
        raise ValueError(f"{nome}: fora do intervalo permitido [{lo}, {hi}].")
    return coerced

def resolver_caminho_modelo(preferido: str | None = None) -> str:
    candidatos = []
    if preferido:
        candidatos.append(preferido)
    candidatos.append(os.path.join(os.getcwd(), "modelo_treinado.keras"))
    candidatos.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "modelo_treinado.keras"))
    candidatos.append("/mnt/data/modelo_treinado.keras")
    for path in candidatos:
        if path and os.path.isfile(path):
            return path
    raise FileNotFoundError(
        "Não encontrei 'modelo_treinado.keras'. Coloque o arquivo no mesmo diretório deste script "
        "ou forneça --modelo /caminho/para/modelo_treinado.keras"
    )

@dataclass
class Predictor:
    model_path: str
    model: tf.keras.Model | None = None

    def load(self):
        if self.model is not None:
            return
        self.model = tf.keras.models.load_model(self.model_path)

    def predict_one(self, valores: Dict[str, float]) -> float:
        self.load()
        assert self.model is not None
        x = np.array([[
            float(valores[n]) for n in FEATURES
        ]], dtype=np.float32)
        y = self.model.predict(x, verbose=0)
        prob = float(y.reshape(-1)[0])
        prob = max(0.0, min(1.0, prob))
        return prob

    def predict_many(self, linhas: List[Dict[str, float]]) -> List[float]:
        self.load()
        assert self.model is not None
        if not linhas:
            return []
        x = np.array([[float(l[n]) for n in FEATURES] for l in linhas], dtype=np.float32)
        y = self.model.predict(x, verbose=0).reshape(-1)
        probs = [float(max(0.0, min(1.0, p))) for p in y]
        return probs

def perguntar_interativo() -> Dict[str, float]:
    print("Digite os valores solicitados. Use '.' ou ',' para decimais onde aplicável.")
    dados = {}
    for nome in FEATURES:
        while True:
            try:
                raw = input(f"{nome} ({RANGES[nome][0]}..{RANGES[nome][1]}): ").strip()
                val = _coerce_number(raw, RANGES[nome][2])
                val = validar_feature(nome, val)
                dados[nome] = float(val)
                break
            except KeyboardInterrupt:
                print("\nInterrompido pelo usuário.")
                sys.exit(1)
            except Exception as e:
                print(f"Erro: {e}")
    return dados

def rodar_interativo(args):
    modelo = resolver_caminho_modelo(args.modelo)
    predictor = Predictor(modelo)
    try:
        dados = perguntar_interativo()
        prob = predictor.predict_one(dados)
        print(f"\nChance of Admit prevista: {prob*100:.2f}%")
    except Exception as e:
        print("Falha ao prever:", e)
        traceback.print_exc()

def rodar_csv(args):
    if not _PANDAS_OK:
        print("Para CSV em lote, instale pandas: `pip install pandas`", file=sys.stderr)
        sys.exit(2)
    import pandas as pd
    modelo = resolver_caminho_modelo(args.modelo)
    predictor = Predictor(modelo)
    if not os.path.isfile(args.csv):
        print(f"Arquivo CSV não encontrado: {args.csv}", file=sys.stderr)
        sys.exit(2)
    df = pd.read_csv(args.csv)
    faltando = [c for c in FEATURES if c not in df.columns]
    if faltando:
        print("CSV inválido. Faltam colunas:", ", ".join(faltando), file=sys.stderr)
        sys.exit(2)
    linhas: List[Dict[str, float]] = []
    erros: List[Tuple[int, str]] = []
    for idx, row in df.iterrows():
        try:
            d = {}
            for nome in FEATURES:
                d[nome] = float(validar_feature(nome, row[nome]))
            linhas.append(d)
        except Exception as e:
            erros.append((idx, str(e)))
    probs = predictor.predict_many(linhas)
    df_validas = df.drop(index=[i for i, _ in erros]).copy()
    df_validas["Chance of Admit (%)"] = [round(p * 100.0, 2) for p in probs]
    saida = args.saida or "resultados.csv"
    df_validas.to_csv(saida, index=False, encoding="utf-8-sig")
    print(f"Processadas {len(linhas)} linhas válidas. Salvo em: {saida}")
    if erros:
        print(f"Atenção: {len(erros)} linha(s) foram ignoradas por erro de validação.")
        for i, msg in erros[:5]:
            print(f" - Linha {i}: {msg}")
        if len(erros) > 5:
            print(" ...")

class AppGUI:
    def __init__(self, root: "tk.Tk", model_path: str):
        self.root = root
        self.root.title("Previsão de Admissão - Keras")
        self.root.geometry("560x520")

        self.predictor = Predictor(model_path)
        self.vars: Dict[str, tk.StringVar] = {}

        frm = ttk.Frame(root, padding=16)
        frm.pack(fill="both", expand=True)

        titulo = ttk.Label(frm, text="Preencha os dados do candidato", font=("Segoe UI", 14, "bold"))
        titulo.pack(anchor="w", pady=(0, 12))

        grid = ttk.Frame(frm)
        grid.pack(fill="x")

        for i, nome in enumerate(FEATURES):
            ttk.Label(grid, text=nome).grid(row=i, column=0, sticky="w", padx=(0, 8), pady=6)
            v = tk.StringVar()
            self.vars[nome] = v
            entry = ttk.Entry(grid, textvariable=v, width=18)
            entry.grid(row=i, column=1, sticky="w", pady=6)
            hint = ttk.Label(grid, foreground="#666", text=f"[{RANGES[nome][0]}..{RANGES[nome][1]}]")
            hint.grid(row=i, column=2, sticky="w", padx=(6,0))

        btns = ttk.Frame(frm)
        btns.pack(fill="x", pady=(18, 8))

        ttk.Button(btns, text="Prever", command=self.on_prever).pack(side="left")
        ttk.Button(btns, text="Limpar", command=self.on_limpar).pack(side="left", padx=8)
        ttk.Button(btns, text="CSV em Lote", command=self.on_csv).pack(side="left", padx=8)

        self.result_var = tk.StringVar(value="Chance of Admit: —")
        res_lbl = ttk.Label(frm, textvariable=self.result_var, font=("Segoe UI", 12, "bold"))
        res_lbl.pack(anchor="w", pady=(8, 4))

        self.msg_var = tk.StringVar(value="")
        msg_lbl = ttk.Label(frm, textvariable=self.msg_var, foreground="#555", wraplength=520, justify="left")
        msg_lbl.pack(fill="x", pady=(0, 6))

        rodape = ttk.Label(frm, text="Dica: valores com vírgula são aceitos (ex.: 8,75).", foreground="#777")
        rodape.pack(anchor="w", pady=(6, 0))

    def on_prever(self):
        try:
            dados = {}
            for nome in FEATURES:
                raw = self.vars[nome].get().strip()
                if raw == "":
                    raise ValueError(f"Preencha o campo '{nome}'.")
                val = _coerce_number(raw, RANGES[nome][2])
                val = validar_feature(nome, val)
                dados[nome] = float(val)

            prob = self.predictor.predict_one(dados)
            self.result_var.set(f"Chance of Admit: {prob*100:.2f}%")
            self.msg_var.set("Previsão gerada com sucesso.")
        except Exception as e:
            messagebox.showerror("Erro", str(e))
            self.msg_var.set(str(e))

    def on_limpar(self):
        for v in self.vars.values():
            v.set("")
        self.result_var.set("Chance of Admit: —")
        self.msg_var.set("")

    def on_csv(self):
        if not _PANDAS_OK:
            messagebox.showwarning("CSV indisponível", "Instale pandas para usar o recurso de CSV em lote.")
            return

        import pandas as pd  # type: ignore

        caminho = filedialog.askopenfilename(
            title="Selecione o CSV de entradas",
            filetypes=[("CSV", "*.csv"), ("Todos os arquivos", "*.*")],
        )
        if not caminho:
            return
        try:
            df = pd.read_csv(caminho)
            faltando = [c for c in FEATURES if c not in df.columns]
            if faltando:
                raise ValueError("CSV inválido. Faltam colunas: " + ", ".join(faltando))

            linhas: List[Dict[str, float]] = []
            erros: List[Tuple[int, str]] = []

            for idx, row in df.iterrows():
                try:
                    d = {}
                    for nome in FEATURES:
                        d[nome] = float(validar_feature(nome, row[nome]))
                    linhas.append(d)
                except Exception as e:
                    erros.append((idx, str(e)))

            probs = self.predictor.predict_many(linhas)
            df_validas = df.drop(index=[i for i, _ in erros]).copy()
            df_validas["Chance of Admit (%)"] = [round(p * 100.0, 2) for p in probs]

            destino = filedialog.asksaveasfilename(
                title="Salvar resultados como...",
                defaultextension=".csv",
                filetypes=[("CSV", "*.csv")],
                initialfile="resultados.csv",
            )
            if not destino:
                return
            df_validas.to_csv(destino, index=False, encoding="utf-8-sig")
            msg = f"Processadas {len(linhas)} linhas válidas. Salvo em: {destino}"
            if erros:
                msg += f" | {len(erros)} linha(s) ignoradas por erro de validação."
            messagebox.showinfo("Concluído", msg)
            self.msg_var.set(msg)
        except Exception as e:
            messagebox.showerror("Erro ao processar CSV", str(e))
            self.msg_var.set(str(e))
def build_parser():
    p = argparse.ArgumentParser(description="Previsão de Chance of Admit com modelo Keras.")
    p.add_argument("--modelo", type=str, default=None, help="Caminho para modelo_treinado.keras")
    return p

def main():
    args = build_parser().parse_args()
    if not _TK_OK:
        print("Tkinter não está disponível neste ambiente.", file=sys.stderr)
        sys.exit(2)
    model_path = resolver_caminho_modelo(args.modelo)
    root = tk.Tk()
    try:
        root.call("tk", "scaling", 1.2)
    except Exception:
        pass
    app = AppGUI(root, model_path)
    root.mainloop()

if __name__ == "__main__":
    main()
