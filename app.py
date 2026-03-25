"""
Genomide v2 — GATv2 Pathogenicity Predictor
=============================================
Place in same folder as all genomide_*.* files, then:
    streamlit run app.py

Inference strategy (solves the single-node problem):
    When predicting a NEW variant, we don't predict on a 1-node graph.
    Instead we:
      1. Find k=6 nearest neighbors from the TRAINING data (by feature distance)
      2. Build a local subgraph: [new_variant] + [k neighbors] = 7 nodes
      3. Run GATv2 on this subgraph — it genuinely attends over similar known variants
      4. Return prediction for node 0 (the new variant)

    This means GATv2 is actually doing graph reasoning:
    "Given that my 6 most similar known variants look like X,
     what is the pathogenicity of this new variant?"
"""

import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
import pickle, json, os

# ══════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Genomide | GATv2 Predictor",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ══════════════════════════════════════════════════════════════════
# STYLES
# ══════════════════════════════════════════════════════════════════
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');
  html, body, [class*="css"] {
      font-family: 'IBM Plex Sans', sans-serif;
      background-color: #0d1117; color: #c9d1d9;
  }
  .stApp { background-color: #0d1117; }
  h1 { font-family: 'IBM Plex Mono', monospace; color: #58a6ff !important; }
  h2, h3 { color: #c9d1d9 !important; }
  .stButton>button {
      width:100%; background: linear-gradient(135deg,#238636,#2ea043);
      color:white; font-weight:600; border:none; padding:0.6rem;
      border-radius:6px; font-family:'IBM Plex Mono',monospace;
  }
  .metric-box {
      background:#161b22; border:1px solid #30363d; border-radius:8px;
      padding:14px 18px; text-align:center; margin-bottom:8px;
  }
  .metric-box .label { font-size:11px; color:#8b949e; text-transform:uppercase; letter-spacing:1px; }
  .metric-box .value { font-size:26px; font-family:'IBM Plex Mono',monospace; color:#58a6ff; font-weight:600; }
  .result-card { padding:24px; border-radius:10px; text-align:center; margin:12px 0; }
  .ood-warning {
      background:#272115; border-left:4px solid #d29922; padding:10px 14px;
      border-radius:4px; font-size:13px; color:#e3b341; margin:8px 0;
  }
  .feat-row {
      display:flex; justify-content:space-between; align-items:center;
      padding:6px 0; border-bottom:1px solid #21262d; font-size:13px;
  }
  .disclaimer {
      background:#1c1c1c; border:1px solid #444; border-radius:6px;
      padding:10px 14px; font-size:11px; color:#8b949e; margin-top:20px;
  }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
# MODEL ARCHITECTURE  (must exactly match train_gnn.py)
# ══════════════════════════════════════════════════════════════════
try:
    from torch_geometric.nn import GATv2Conv, BatchNorm as PyGBatchNorm
    HAS_PYG = True
except ImportError:
    HAS_PYG = False

class DeepGATv2(torch.nn.Module):
    def __init__(self, num_features, hidden=128, dropout=0.3):
        super().__init__()
        self.dropout = dropout
        self.gat1 = GATv2Conv(num_features, hidden, heads=4,  dropout=dropout, concat=True)
        self.bn1  = PyGBatchNorm(hidden * 4)
        self.gat2 = GATv2Conv(hidden * 4,  hidden, heads=2,  dropout=dropout, concat=True)
        self.bn2  = PyGBatchNorm(hidden * 2)
        self.gat3 = GATv2Conv(hidden * 2,  hidden, heads=1,  dropout=dropout, concat=False)
        self.bn3  = PyGBatchNorm(hidden)
        self.residual_proj = torch.nn.Linear(hidden * 2, hidden, bias=False)
        self.fc1 = torch.nn.Linear(hidden, 64)
        self.fc2 = torch.nn.Linear(64, 1)

    def forward(self, x, edge_index):
        x = F.elu(self.bn1(self.gat1(x, edge_index)))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.gat2(x, edge_index)
        x = self.bn2(x)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        residual = self.residual_proj(x)
        x = F.elu(self.bn3(self.gat3(x, edge_index)) + residual)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.fc2(F.elu(self.fc1(x)))

# ══════════════════════════════════════════════════════════════════
# LOAD RESOURCES
# ══════════════════════════════════════════════════════════════════
REQUIRED_FILES = {
    'model':          'genomide_gatv2.pth',
    'scaler':         'genomide_scaler.pkl',
    'metrics':        'genomide_metrics.json',
    'ood':            'genomide_ood.json',
    'features':       'genomide_features.json',
    'train_features': 'genomide_train_features.npy',
    'train_labels':   'genomide_train_labels.npy',
}

@st.cache_resource
def load_resources():
    if not HAS_PYG:
        st.error("torch_geometric not installed. Run: pip install torch_geometric")
        st.stop()

    missing = [v for v in REQUIRED_FILES.values() if not os.path.exists(v)]
    if missing:
        st.error(f"Missing files: {missing}\n\nRun train_gnn.py first.")
        st.stop()

    with open(REQUIRED_FILES['scaler'],   'rb') as f: scaler   = pickle.load(f)
    with open(REQUIRED_FILES['metrics'])       as f: metrics  = json.load(f)
    with open(REQUIRED_FILES['ood'])           as f: ood      = json.load(f)
    with open(REQUIRED_FILES['features'])      as f: feat_cols = json.load(f)

    train_X = np.load(REQUIRED_FILES['train_features'])
    train_y = np.load(REQUIRED_FILES['train_labels'])

    model = DeepGATv2(num_features=len(feat_cols))
    state = torch.load(REQUIRED_FILES['model'], map_location='cpu')
    model.load_state_dict(state)
    model.eval()

    return model, scaler, metrics, ood, feat_cols, train_X, train_y

try:
    model, scaler, metrics, ood_bounds, feature_cols, train_X, train_y = load_resources()
except Exception as e:
    st.error(f"Load error: {e}")
    st.stop()

# ══════════════════════════════════════════════════════════════════
# CONSEQUENCE MAP
# ══════════════════════════════════════════════════════════════════
CONSEQUENCE_OPTIONS = {
    "Stop gained (nonsense)":  4,
    "Frameshift":              4,
    "Splice acceptor":         4,
    "Splice donor":            4,
    "Start lost":              4,
    "Missense":                3,
    "Inframe deletion":        3,
    "Inframe insertion":       3,
    "Splice region":           2,
    "Synonymous":              1,
    "Intronic":                1,
    "5' UTR":                  1,
    "3' UTR":                  1,
    "Upstream / Downstream":   0,
    "Intergenic":              0,
}

# ══════════════════════════════════════════════════════════════════
# INFERENCE: build local k-NN subgraph around new variant
# ══════════════════════════════════════════════════════════════════
def predict_with_graph(input_scaled, k=6):
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k, metric='euclidean')
    nn.fit(train_X)
    _, indices     = nn.kneighbors(input_scaled)
    neighbor_idx   = indices[0]
    neighbor_X     = train_X[neighbor_idx]
    neighbor_y     = train_y[neighbor_idx]

    all_X   = np.vstack([input_scaled, neighbor_X])
    n_nodes = len(all_X)

    edges_src, edges_dst = [], []
    for i in range(1, n_nodes):
        edges_src += [0, i]
        edges_dst += [i, 0]
    for i in range(1, n_nodes):
        for j in range(i+1, n_nodes):
            edges_src += [i, j]
            edges_dst += [j, i]

    x_tensor   = torch.tensor(all_X, dtype=torch.float)
    edge_index  = torch.tensor([edges_src, edges_dst], dtype=torch.long)

    with torch.no_grad():
        logits = model(x_tensor, edge_index)
        prob   = torch.sigmoid(logits[0]).item()
        logit  = logits[0].item()

    return prob, logit, neighbor_y

# ══════════════════════════════════════════════════════════════════
# OOD DETECTION
# ══════════════════════════════════════════════════════════════════
def check_ood(raw_input):
    warnings_out = []
    for feat, val in raw_input.items():
        if feat not in ood_bounds: continue
        b = ood_bounds[feat]
        if val < b['p01'] or val > b['p99']:
            warnings_out.append(
                f"<b>{feat}</b> = {val:.4f} outside training range "
                f"[{b['p01']:.4f} – {b['p99']:.4f}]"
            )
    return warnings_out

# ══════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════
st.markdown("""
<div style="padding:1rem 0 0.5rem 0;">
  <h1 style="font-size:2.2rem; margin-bottom:0;">
    🧬 Genomide
    <span style="color:#3fb950; font-size:0.9rem; vertical-align:middle; margin-left:8px;">
      v2 · GATv2
    </span>
  </h1>
  <p style="color:#8b949e; font-size:0.85rem; margin-top:4px;">
    Graph Attention Network v2 · Local k-NN Subgraph Inference · 27,834 variant training set
  </p>
</div>
""", unsafe_allow_html=True)
st.markdown("---")

# ══════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════
col_left, col_right = st.columns([1, 1.4], gap="large")

with col_left:
    st.markdown("### 📝 Variant Features")
    st.caption("All obtainable from Ensembl VEP or gnomAD. Fields marked ✱ carry highest weight.")

    with st.form("prediction_form"):
        st.markdown("**✱ Variant Consequence**")
        consequence_label = st.selectbox("Select consequence type:",
            list(CONSEQUENCE_OPTIONS.keys()), index=5,
            help="VEP consequence. Stop/frameshift/splice = severity 4.")
        csev = CONSEQUENCE_OPTIONS[consequence_label]

        st.markdown("---")
        st.markdown("**✱ Functional & Structural Scores**")
        c1, c2 = st.columns(2)
        with c1:
            sift = st.number_input("SIFT score", 0.0, 1.0, 0.05, 0.01, "%.3f",
                help="0=Deleterious. VEP: 'deleterious(0.032)' → enter 0.032")
        with c2:
            polyphen = st.number_input("PolyPhen-2 score", 0.0, 1.0, 0.85, 0.01, "%.3f",
                help="1=Probably Damaging. VEP: 'probably_damaging(0.923)' → enter 0.923")

        st.markdown("---")
        st.markdown("**Allele Frequencies** (0.0 if novel)")
        c3, c4, c5 = st.columns(3)
        with c3:
            af_max  = st.number_input("AF_MAX",  0.0, 1.0, 0.0, format="%.5f")
        with c4:
            af_esp  = st.number_input("AF_ESP",  0.0, 1.0, 0.0, format="%.5f")
        with c5:
            af_exac = st.number_input("AF_EXAC", 0.0, 1.0, 0.0, format="%.5f")

        st.markdown("---")
        st.markdown("**Evolutionary & Gene Tolerance**")
        c6, c7 = st.columns(2)
        with c6:
            blosum  = st.slider("BLOSUM62", -3, 3, -1,
                help="Negative = evolution rejects this substitution")
        with c7:
            loftool = st.slider("LoFtool", 0.0, 1.0, 0.1, 0.01,
                help="Lower = gene cannot tolerate loss-of-function")

        st.markdown("---")
        chrom = st.selectbox("Chromosome:",
                             [str(i) for i in range(1,23)]+['X','Y'], index=0)
        chrom_enc = {'X':23,'Y':24}.get(chrom, int(chrom))

        submitted = st.form_submit_button("🚀 Analyse Variant")

with col_right:
    st.markdown("### 🔬 Analysis Results")

    if submitted:
        af_combined       = max(af_max, af_esp, af_exac)
        af_novel          = 1.0 if af_combined == 0 else 0.0
        sift_poly_product = sift * polyphen
        sift_poly_sum     = sift + polyphen

        raw_input = {
            'AF_MAX': af_max, 'AF_ESP': af_esp, 'AF_EXAC': af_exac,
            'af_combined': af_combined, 'af_novel': af_novel,
            'SIFT_score': sift, 'PolyPhen_score': polyphen,
            'sift_poly_product': sift_poly_product,
            'sift_poly_sum': sift_poly_sum,
            'BLOSUM62': float(blosum), 'LoFtool': loftool,
            'consequence_severity': float(csev),
            'chrom_encoded': float(chrom_enc),
        }
        input_array  = np.array([[raw_input[f] for f in feature_cols]], dtype=np.float32)
        input_scaled = scaler.transform(input_array)

        ood_warnings = check_ood(raw_input)
        if ood_warnings:
            st.markdown(
                '<div class="ood-warning">⚠️ <b>Out-of-distribution warning</b><br>' +
                '<br>'.join(ood_warnings) + '</div>',
                unsafe_allow_html=True
            )

        with st.spinner("Building local graph & running GATv2..."):
            prob, logit, neighbor_labels = predict_with_graph(input_scaled, k=6)

        if prob >= 0.80:
            status,color,border,icon = "PATHOGENIC","#f85149","#da3633","⚠️"
            acmg = "Likely Pathogenic / Pathogenic — ACMG Class IV–V"
            msg  = "Strong pathogenic evidence. Clinical genetics referral recommended."
        elif prob >= 0.50:
            status,color,border,icon = "LIKELY PATHOGENIC","#e3b341","#9e6a03","🔶"
            acmg = "Uncertain Significance — Pathogenic leaning — ACMG Class III+"
            msg  = "Moderate pathogenic evidence. Segregation/functional data may reclassify."
        elif prob >= 0.20:
            status,color,border,icon = "VUS","#8b949e","#484f58","❓"
            acmg = "Variant of Uncertain Significance — ACMG Class III"
            msg  = "Conflicting signals. Evidence-based clinical review required."
        elif prob >= 0.05:
            status,color,border,icon = "LIKELY BENIGN","#3fb950","#238636","🟢"
            acmg = "Likely Benign — ACMG Class II"
            msg  = "Predominantly benign features."
        else:
            status,color,border,icon = "BENIGN","#238636","#196127","✅"
            acmg = "Benign — ACMG Class I"
            msg  = "Likely a normal polymorphism. No further workup indicated."

        st.markdown(f"""
        <div class="result-card" style="background:{color}22; border:2px solid {border};">
          <h1 style="color:{color}; font-family:'IBM Plex Mono',monospace; margin:0;">
            {icon} {status}
          </h1>
          <h3 style="color:{color}; font-family:'IBM Plex Mono',monospace; margin:4px 0 0 0;">
            Probability: {prob:.4f}
          </h3>
          <p style="color:#c9d1d9; margin:8px 0 0 0; font-size:0.85rem;">{acmg}</p>
        </div>""", unsafe_allow_html=True)

        ca, cb, cc = st.columns([15,70,15])
        with ca: st.caption("Benign")
        with cb: st.progress(float(prob))
        with cc: st.caption("Pathogenic")
        st.info(f"💬 {msg}")

        tab1, tab2, tab3, tab4 = st.tabs(
            ["🕸️ Graph Context", "📊 Features", "🔢 Raw Inputs", "🏥 Clinical"])

        with tab1:
            n_path = int(neighbor_labels.sum())
            n_ben  = len(neighbor_labels) - n_path
            st.markdown("**Local inference graph — GATv2 attended over these neighbors:**")
            st.markdown(f"""
            <div style="background:#161b22;border:1px solid #30363d;border-radius:8px;padding:14px;font-size:13px;">
              <div style="color:#8b949e; margin-bottom:10px;">
                7-node subgraph: <b style="color:#58a6ff">query variant (node 0)</b>
                + <b style="color:#c9d1d9">6 nearest training neighbors</b>
              </div>
              <div>Neighbor labels:&nbsp;
                <span style="color:#f85149;">● {n_path} pathogenic</span>&nbsp;&nbsp;
                <span style="color:#3fb950;">● {n_ben} benign</span>
              </div>
            """, unsafe_allow_html=True)
            for i, lbl in enumerate(neighbor_labels):
                dot_col = "#f85149" if lbl == 1 else "#3fb950"
                lbl_txt = "Pathogenic" if lbl == 1 else "Benign"
                st.markdown(
                    f'<div style="font-size:12px;color:#8b949e;padding:2px 0;">'
                    f'Neighbor {i+1}: <span style="color:{dot_col};">● {lbl_txt}</span>'
                    f'</div>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
            st.caption(
                "GATv2 computes attention weights for each neighbor edge. "
                "A neighborhood dominated by pathogenic variants strongly pulls "
                "the query's representation toward pathogenicity."
            )

        with tab2:
            feat_display = {
                'AF_MAX':'AF MAX','AF_ESP':'AF ESP','AF_EXAC':'AF EXAC',
                'af_combined':'AF Combined','af_novel':'Novel Variant',
                'SIFT_score':'SIFT','PolyPhen_score':'PolyPhen',
                'sift_poly_product':'SIFT×PolyPhen','sift_poly_sum':'SIFT+PolyPhen',
                'BLOSUM62':'BLOSUM62','LoFtool':'LoFtool',
                'consequence_severity':'Consequence','chrom_encoded':'Chromosome'
            }
            for feat in feature_cols:
                val = raw_input[feat]
                st.markdown(
                    f'<div class="feat-row">'
                    f'<span style="color:#c9d1d9;min-width:160px">{feat_display.get(feat,feat)}</span>'
                    f'<span style="color:#58a6ff;font-family:monospace">{val:.4f}</span>'
                    f'</div>', unsafe_allow_html=True)

        with tab3:
            df_in = pd.DataFrame({
                'Feature':    list(raw_input.keys()),
                'Raw Value':  [f"{v:.5f}" for v in raw_input.values()],
                'Scaled (Z)': [f"{v:.3f}"  for v in input_scaled[0]],
            })
            st.dataframe(df_in, hide_index=True, use_container_width=True)
            st.markdown(
                f'<div style="font-family:monospace;font-size:12px;color:#8b949e;margin-top:8px;">'
                f'GATv2 logit: {logit:.4f} &nbsp;|&nbsp; sigmoid({logit:.4f}) = {prob:.4f}'
                f'</div>', unsafe_allow_html=True)

        with tab4:
            st.markdown("#### ACMG/AMP 5-Tier Classification")
            acmg_df = pd.DataFrame({
                'Class': ['I – Benign','II – Likely Benign','III – VUS',
                          'IV – Likely Pathogenic','V – Pathogenic'],
                'Prob Range': ['< 0.05','0.05–0.20','0.20–0.50','0.50–0.80','≥ 0.80'],
                'Clinical Action': [
                    'No further workup',
                    'Note in report',
                    'Functional/segregation studies',
                    'Confirm with family data',
                    'Clinical genetics referral'
                ]
            })
            st.dataframe(acmg_df, hide_index=True, use_container_width=True)
            st.markdown("""
            #### Evidence This Model Cannot Assess
            - **De novo status** — requires parental sequencing
            - **Segregation** — requires family pedigree analysis
            - **Functional assays** — requires wet-lab experiments
            - **Phenotype match** — requires full clinical record
            - **Compound heterozygosity** — requires phased sequencing
            """)

    else:
        st.markdown("""
        <div style="text-align:center; padding:60px 20px; color:#484f58;">
          <div style="font-size:4rem;">🧬</div>
          <p style="font-size:1rem; margin-top:12px;">
            Enter variant features on the left<br>
            and click <b style="color:#3fb950">Analyse Variant</b>
          </p>
          <p style="font-size:0.8rem; color:#30363d; margin-top:8px;">
            GATv2 will build a 7-node local graph<br>
            and attend over your variant's nearest training neighbors
          </p>
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("""
<div class="disclaimer">
  <b>⚕️ Clinical Disclaimer:</b> Genomide is a <i>research and educational tool</i>.
  All predictions must be integrated with full clinical evidence per ACMG/AMP guidelines.
  Not validated as a clinical diagnostic device.
</div>
<p style="text-align:center; color:#484f58; font-size:11px; margin-top:10px;">
  Genomide v2 · GATv2 (3-layer) · k-NN graph (k=6) · 13 features · 27,834 variants · No CADD leakage
</p>
""", unsafe_allow_html=True)
