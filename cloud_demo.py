"""Faculty demonstration only: approved, predefined SNVs; no uploads or persistent history."""
import json, time, hashlib
from threading import RLock
from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.express as px
from application.shared_ui import ROOT, CSS, NOTICE, STRATEGIES, hero, molecular_atlas, render_sequence, classify_direction, DIRECTION_COLORS
from application.research_dashboard import load_research, METRICS, PRIMARY, PLOTS

st.set_page_config(page_title='GeneInsight AI | Faculty demonstration',page_icon='🧬',layout='wide')
st.markdown(CSS,unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def verified_examples():
    # The exporter supplies only verified, approved public development windows.
    path=ROOT/'deployment/demo_windows.json'
    manifest=json.loads((ROOT/'deployment/demo_manifest.json').read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest['windows_sha256']:
        raise ValueError('Demo windows checksum mismatch')
    if hashlib.sha256((ROOT/'reports/stage11/frozen_protocol.json').read_bytes()).hexdigest()!=manifest['protocol_sha256']:
        raise ValueError('Demo protocol mismatch')
    rows=json.loads(path.read_text())
    if not 1<=len(rows)<=20: raise ValueError('Invalid approved example set')
    return rows

@st.cache_resource(show_spinner=False)
def resources():
    import torch
    from application.inference import GeneInsightEngine
    torch.set_num_threads(1)
    return GeneInsightEngine(root=ROOT,device='cpu'),RLock()

def examples():
    try: return verified_examples()
    except Exception:
        st.error('Verified public examples unavailable. Contact the project administrator.'); st.stop()

def get_result(row,op):
    engine,lock=resources()
    seq=row['sequences']; start=time.perf_counter()
    with lock:
        pred=engine.predict(seq['reference_sequence'],seq['alternate_sequence'],operating_point=op)
    expected=row['expected'][op]
    if (abs(pred['raw_score']-expected['raw_score'])>2e-4 or
        abs(pred['calibrated_score']-expected['calibrated_score'])>2e-4 or
        pred['classification']!=expected['classification'] or
        abs(pred['threshold']-expected['threshold'])>1e-12 or
        pred['model_sha256']!=expected['model_sha256'] or
        pred['protocol_sha256']!=expected['protocol_sha256']):
        raise RuntimeError('Cloud inference does not match local frozen inference')
    return {'sequences':seq,'prediction':pred,'elapsed_seconds':time.perf_counter()-start}

def title(row):
    v=row['sequences']['variant']
    return f"{v['chromosome']}:{v['position']} {v['reference']}>{v['alternate']}"

def summary(result):
    pred=result['prediction']; seq=result['sequences']
    a,b,c=st.columns(3); a.metric('Predicted class',pred['classification']); b.metric('Calibrated score',f"{pred['calibrated_score']:.2%}"); c.metric('Frozen threshold',f"{pred['threshold']:.2%}")
    st.caption('Model score is not a personal disease risk estimate.')
    st.markdown('**Reference**'); render_sequence(seq['reference_sequence']); st.markdown('**Alternate**'); render_sequence(seq['alternate_sequence'])
    st.dataframe(pd.DataFrame.from_dict(pred['hmm_details'],orient='index'),use_container_width=True)
    st.download_button('Download analysis JSON',json.dumps(result,indent=2,allow_nan=False),'geneinsight_demo.json','application/json')

def overview():
    hero('ATLAS 00 / FACULTY DEMONSTRATION','Decode the genome.','Explore a frozen sequence-based variant research model using predefined public examples.')
    molecular_atlas(); a,b,c=st.columns(3); a.metric('Verified sequence pairs','1,535,029'); b.metric('DNA window','201 bp'); c.metric('Reference','GRCh38')
    st.info('This demonstration uses the original joint_hybrid checkpoint. Only exported, locally verified 201-base GRCh38 windows are available. The full genome is not hosted. Custom inputs, uploads, persistent history and participant data collection are disabled.')

def single():
    hero('ATLAS 01 / VARIANT LENS','A single base. A new question.','Select an approved development-set example.')
    rows=examples(); i=st.selectbox('Public example',range(len(rows)),format_func=lambda n:title(rows[n])); op=st.radio('Frozen operating point',list(STRATEGIES)); key=(i,op)
    if st.button('Analyze approved variant',type='primary'):
        st.session_state.pop('demo_result',None); st.session_state.pop('demo_xai',None)
        try:
            with st.spinner('Analyzing…'): result=get_result(rows[i],STRATEGIES[op])
            st.session_state['demo_result']=(key,result)
        except Exception: st.error('Inference failed. Contact the project administrator.')
    saved=st.session_state.get('demo_result')
    if saved and saved[0]==key:
        summary(saved[1]); st.caption('Open Molecular Signals to explain this prediction.')

def batch():
    hero('ATLAS 02 / VARIANT ATLAS','Read variation at scale.','Analyze a bounded set of approved public examples; no file uploads.')
    rows=examples(); n=st.select_slider('Number of examples',options=sorted(set([1,min(5,len(rows)),min(10,len(rows)),len(rows)]))); op=st.radio('Frozen operating point',list(STRATEGIES),key='batchop'); key=(n,op)
    st.dataframe(pd.DataFrame([r['sequences']['variant'] for r in rows[:n]]),hide_index=True)
    if st.button('Analyze approved batch',type='primary'):
        st.session_state.pop('demo_batch',None)
        try:
            progress=st.progress(0.0); output=[]
            for i,row in enumerate(rows[:n]):
                p=get_result(row,STRATEGIES[op])['prediction']; output.append({**row['sequences']['variant'],'classification':p['classification'],'raw_score':p['raw_score'],'calibrated_score':p['calibrated_score'],'threshold':p['threshold'],'model_sha256':p['model_sha256'],'protocol_sha256':p['protocol_sha256']}); progress.progress((i+1)/n)
            st.session_state['demo_batch']=(key,output)
        except Exception: st.error('Batch failed. Contact the project administrator.')
    saved=st.session_state.get('demo_batch')
    if saved and saved[0]==key:
        df=pd.DataFrame(saved[1]); st.dataframe(df,hide_index=True); st.bar_chart(df.classification.value_counts()); st.download_button('Download demo batch CSV',df.to_csv(index=False),'geneinsight_demo_batch.csv','text/csv')

def xai():
    from application.explainability import explain_variant
    hero('ATLAS 03 / MOLECULAR SIGNALS','Follow the signal.','Integrated Gradients on the frozen raw pathogenic-class logit.')
    saved=st.session_state.get('demo_result')
    if not saved: st.info('Analyze an approved single variant first.'); return
    key,result=saved; seq=result['sequences']; pred=result['prediction']; v=seq['variant']; st.write(f"{v['chromosome']}:{v['position']} {v['reference']}>{v['alternate']}")
    if st.button('Explain approved variant',type='primary'):
        st.session_state.pop('demo_xai',None)
        try:
            engine,lock=resources()
            with st.spinner('Calculating attributions…'),lock: e=explain_variant(engine,seq['reference_sequence'],seq['alternate_sequence'],expected_prediction=pred)
            st.session_state['demo_xai']=(key,e)
        except Exception: st.error('Explanation failed. Contact the project administrator.')
    stored=st.session_state.get('demo_xai')
    if not stored or stored[0]!=key: return
    e=stored[1]; st.success('Numerical completeness passed.') if e['completeness_ok'] else st.warning('At least one completeness check failed; interpret cautiously.')
    pos=pd.DataFrame(e['position_attributions']); mode=st.radio('Contrast',['context','mutation']); col=mode+'_signed_ig'; pos['Direction']=pos[col].map(classify_direction); fig=px.bar(pos,x='relative_position',y=col,color='Direction',color_discrete_map=DIRECTION_COLORS,hover_data=['reference_base','alternate_base']); fig.add_vline(x=0); st.plotly_chart(fig,use_container_width=True)
    hmm=pd.DataFrame(e['hmm_attributions']); st.plotly_chart(px.bar(hmm,x='logit_attribution',y='feature',orientation='h',hover_data=['feature_value','baseline_value']),use_container_width=True); st.dataframe(pd.DataFrame.from_dict(e['diagnostics'],orient='index'))
    st.caption('Conditional contrasts are not biological effects; the separate attributions are not additive.')
    st.download_button('Download explanation JSON',json.dumps(e,indent=2,allow_nan=False),'geneinsight_demo_xai.json','application/json')

def evidence():
    hero('ATLAS 04 / EVIDENCE LAB','Measure what the model learned.','Original aggregate held-out evaluation; no model selection or retraining.')
    try: r=load_research(ROOT)
    except Exception: st.error('Original verified reports unavailable. Contact the administrator.'); return
    op=st.radio('Operating point',['max_f1','recall_target']); df=r['metrics']; view=df[df.operating_point==op]; metric=st.selectbox('Metric',list(METRICS),format_func=METRICS.get); st.plotly_chart(px.bar(view.sort_values(metric),x=metric,y='model',orientation='h'),use_container_width=True); st.dataframe(view[['model','threshold',*METRICS]],hide_index=True); g=r['gain']; st.write(f"Primary hybrid minus matched CNN AP: {100*g['estimate']:+.4f} pp; 95% group-bootstrap interval [{100*g['ci_low']:+.4f}, {100*g['ci_high']:+.4f}] pp."); st.caption('Conditional on trained models and group assumptions; other comparisons exploratory.')
    for name,label in PLOTS.items():
        path=r['folder']/name
        if path.is_file():
            with st.expander(label): st.image(str(path))

page=st.navigation([st.Page(overview,title='Molecular Atlas',default=True),st.Page(single,title='Variant Lens'),st.Page(batch,title='Variant Atlas'),st.Page(xai,title='Molecular Signals'),st.Page(evidence,title='Evidence Lab')])
with st.sidebar:
    st.markdown('<div class="gi-brand"><div class="gi-brand-name">Gene<span>Insight</span> AI</div><div class="gi-brand-sub">MOLECULAR OBSERVATORY</div></div>',unsafe_allow_html=True); st.caption('Private cloud faculty demonstration • Public examples only • No persistent user storage')
page.run(); st.caption(NOTICE)
