"""Common resources and theme-aware Streamlit components."""
from pathlib import Path
from threading import RLock
import csv, io, html
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
BASES = list('ACGT')
CHROMOSOMES = [str(i) for i in range(1,23)]+['X','Y','M']
STRATEGIES = {'Maximum F1 (development)':'max_f1','Recall-prioritized (development)':'recall_target'}
NOTICE = 'Research use only. Predictions are not clinical diagnoses, personal disease risk estimates or treatment recommendations. Use public demonstration variants only.'
CSS = """<style>
/* Molecular Observatory: theme-aware, offline, native Streamlit controls. */
:root{--gi-mint:#66dbc5;--gi-violet:#b3a2fa;--gi-gold:#e6be73;--gi-line:rgba(137,166,169,.23)}
.block-container{max-width:1260px;padding-top:2.2rem;padding-bottom:3rem}
[data-testid="stSidebar"]{border-right:1px solid var(--gi-line)}
[data-testid="stSidebarNav"] a{border-radius:10px;padding-top:.48rem;padding-bottom:.48rem;transition:background-color .15s ease}
[data-testid="stSidebarNav"] a[aria-current="page"]{border-left:2px solid var(--gi-mint);background:rgba(102,219,197,.12)}
[data-testid="stSidebarNav"] a:hover{background:rgba(102,219,197,.08)}
h1,h2,h3{letter-spacing:-.035em;line-height:1.16}
[data-testid="stHeading"] h1,.stApp h1{font-family:Georgia,"Times New Roman",serif;font-weight:500;letter-spacing:-.045em;font-size:clamp(2.15rem,4.8vw,3.7rem);line-height:1.08}
[data-testid="stHeading"] h2,.stApp h2{font-weight:650;letter-spacing:-.035em}
[data-testid="stMetric"]{border:1px solid var(--gi-line);border-radius:16px;padding:16px 17px;background:linear-gradient(135deg,rgba(100,196,184,.05),transparent);min-height:106px}
[data-testid="stMetricLabel"]{font-size:.82rem;letter-spacing:.015em}
[data-testid="stMetricValue"]{font-size:clamp(1.2rem,2.6vw,2.05rem);font-variant-numeric:tabular-nums;letter-spacing:-.045em}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:17px}
.stButton button,.stDownloadButton button,[data-testid="stFormSubmitButton"] button{border-radius:11px;min-height:44px;font-weight:650;transition:transform .14s ease,box-shadow .14s ease}
.stButton button:hover,.stDownloadButton button:hover{transform:translateY(-1px)}
button:focus-visible,a:focus-visible,input:focus-visible{outline:2px solid var(--gi-mint);outline-offset:3px}
.gi-kicker{font-family:ui-monospace,SFMono-Regular,monospace;font-size:.72rem;font-weight:650;letter-spacing:.11em;display:inline-block;padding:.48rem .68rem;border:1px solid var(--gi-line);border-radius:6px;margin:0 0 .65rem;opacity:.88}
.gi-brand{padding:.8rem .1rem .55rem;border-bottom:1px solid var(--gi-line);margin-bottom:.5rem}
.gi-brand-name{font-family:Georgia,"Times New Roman",serif;font-size:1.85rem;line-height:1.05;letter-spacing:-.06em;font-weight:500}
.gi-brand-name span{color:#36a896}.gi-brand-sub{font:600 .68rem ui-monospace,monospace;letter-spacing:.15em;opacity:.72;margin-top:.5rem}
.gi-status{display:inline-flex;align-items:center;gap:.45rem;font:600 .72rem ui-monospace,monospace;opacity:.8;margin:.35rem 0}
.gi-dot{height:7px;width:7px;display:inline-block;border-radius:50%;background:#36a896}
.gi-seq{border:1px solid var(--gi-line);border-radius:12px;padding:16px;font-family:ui-monospace,SFMono-Regular,monospace;line-height:2.05;overflow-wrap:anywhere;background:rgba(125,149,153,.07)}
.gi-seq span{display:inline-block;min-width:.85em;text-align:center;font-weight:650}
.gi-seq .b-A,.gi-key .b-A{color:#e6be73;background:#3d3020}.gi-seq .b-C,.gi-key .b-C{color:#7bf3cf;background:#163b33}.gi-seq .b-G,.gi-key .b-G{color:#d0c0ff;background:#332b4b}.gi-seq .b-T,.gi-key .b-T{color:#ffb3a5;background:#4b2927}
.gi-seq mark{display:inline-block;background:#f4df8e;color:#181b1b;border:2px solid #f8e9ab;border-radius:4px;font-weight:800;padding:0 3px}
.gi-key{font:600 .74rem ui-monospace,monospace;display:flex;gap:8px;flex-wrap:wrap;align-items:center;opacity:.92;margin:.4rem 0 .65rem}.gi-key span{padding:.2rem .36rem;border-radius:4px}
.gi-atlas-caption{display:flex;justify-content:space-between;flex-wrap:wrap;gap:.45rem;font:500 .72rem ui-monospace,monospace;letter-spacing:.04em;opacity:.72;margin:.5rem 0 1.05rem}
@media(max-width:640px){.block-container{padding-top:1.2rem;padding-left:1rem;padding-right:1rem}.gi-seq{font-size:.8rem}.gi-brand-name{font-size:1.55rem}.gi-atlas-caption{font-size:.64rem}}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{transition:none!important;animation:none!important;scroll-behavior:auto!important}}
</style>"""

@st.cache_resource(show_spinner=False)
def resources():
    # Shared across pages and sessions; lock around model/genome/gradient operations.
    from application.inference import GeneInsightEngine
    from application.genome_service import GenomeService
    engine = GeneInsightEngine(root=ROOT,device='cpu')
    return engine,GenomeService(),RLock()

def hero(kicker,title,description):
    st.markdown(f'<div class="gi-kicker">{html.escape(kicker)}</div>',unsafe_allow_html=True)
    st.title(title)
    st.write(description)

def brand():
    st.markdown('<div class="gi-brand"><div class="gi-brand-name">Gene<span>Insight</span> AI</div><div class="gi-brand-sub">MOLECULAR OBSERVATORY</div></div><div class="gi-status"><span class="gi-dot"></span>LOCAL RESEARCH WORKSPACE</div>',unsafe_allow_html=True)


def molecular_atlas():
    st.image(str(ROOT / 'application/assets/molecular_atlas.svg'), use_container_width=True)
    st.markdown('<div class="gi-atlas-caption"><span>DNA / GENETIC INFORMATION</span><span>RNA / BIOLOGICAL EXPRESSION</span></div>', unsafe_allow_html=True)
    st.caption('Conceptual molecular artwork. GeneInsight predicts DNA single-nucleotide variants only; RNA analysis is not implemented.')


def render_sequence(seq):
    # Preserve the exact sequence and explicit mutation position; no artificial bases.
    st.markdown('<div class="gi-key"><span class="b-A">A</span><span class="b-C">C</span><span class="b-G">G</span><span class="b-T">T</span> · highlighted center = SNV</div>',unsafe_allow_html=True)
    cells = []
    for index, base in enumerate(seq):
        safe = html.escape(base)
        if index == 100:
            cells.append(f'<mark title="Central nucleotide, index 100">{safe}</mark>')
        else:
            cls = 'b-' + base if base in 'ACGT' else ''
            cells.append(f'<span class="{cls}">{safe}</span>')
    st.markdown('<div class="gi-seq">'+''.join(cells)+'</div>',unsafe_allow_html=True)


def sample_variants(count=20):
    path=ROOT/'data/processed/splits/validation.csv'
    rows=[]
    with path.open(newline='',encoding='utf-8') as f:
        for row in csv.DictReader(f):
            c=row['vcf_chromosome'].strip().upper().removeprefix('CHR')
            if c=='MT': c='M'
            r,a=row['REF'].upper(),row['ALT'].upper()
            if c in CHROMOSOMES and r in BASES and a in BASES and r!=a:
                rows.append((c,row['vcf_position'],r,a))
                if len(rows)>=count: break
    if not rows: raise ValueError('No supported validation examples.')
    return rows

def sample_csv():
    buf=io.StringIO(newline=''); w=csv.writer(buf); w.writerow(['chromosome','position','REF','ALT']); w.writerows(sample_variants()); return buf.getvalue().encode()

def classify_direction(x):
    return 'Increases logit' if x>0 else 'Decreases logit' if x<0 else 'Zero'

DIRECTION_COLORS={'Increases logit':'#e45756','Decreases logit':'#4387d0','Zero':'#8e8e93'}

def problem(error):
    st.error(str(error)); st.caption('Verify the local artifacts and Step 132/133 tests. No substitute predictions are generated.')
