"""DataSense 2025 offline feature replay demo. No live packet capture or training."""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import joblib
import xgboost as xgb

def find_project_root():
    """Locate the project whether this script is in the root or src."""
    script_dir = Path(__file__).resolve().parent
    candidates = (script_dir, script_dir.parent, Path(r"C:\IIoT_IDS_DataSense2025"))
    for candidate in candidates:
        if (candidate / "configs" / "feature_columns.json").is_file() and (candidate / "dataset" / "processed").is_dir():
            return candidate
    raise FileNotFoundError("Cannot locate the IDS project root. Checked: " + "; ".join(map(str, candidates)))


ROOT = find_project_root()


def load_assets(root=ROOT):
    root = Path(root)
    cfg, models, data = root/'configs', root/'models', root/'dataset'/'processed'
    def read(p):
        return json.loads(p.read_text(encoding='utf-8'))
    cols = read(cfg/'feature_columns.json')
    mc_sets = read(cfg/'ablation_feature_sets.json')
    bc = read(cfg/'binary_feature_sets.json')
    assert bc['input_features'] == cols and float(bc['threshold']) == 0.5
    encoder = joblib.load(models/'label_encoder.joblib')
    classes = encoder.classes_.tolist()
    assert len(classes) == 8 and 'benign' in classes
    assets = {'columns':cols, 'classes':classes, 'benign_id':classes.index('benign')}
    for task, prep, sets, path in [
        ('multi', joblib.load(models/'optimized_preprocessor_Top25.joblib')[:-1], mc_sets, models/'ablation'/'xgboost_top15.json'),
        ('binary', joblib.load(models/'binary'/'preprocessor.joblib'), bc['feature_sets'], models/'binary'/'xgboost_top15.json')]:
        idx = np.asarray(sets['15']['indices'], dtype=int)
        kept = np.asarray(cols)[prep.named_steps['variance'].get_support()]
        assert len(idx) == 15 and kept[idx].tolist() == sets['15']['features'], f'{task}: feature order mismatch'
        model = xgb.XGBClassifier()
        model.load_model(str(path)); model.set_params(device='cpu', n_jobs=4)
        assert model.n_features_in_ == 15
        assert np.array_equal(model.classes_, np.arange(2 if task=='binary' else 8))
        assets[task] = dict(prep=prep, idx=idx, model=model, features=kept[idx].tolist())
    with np.load(data/'random_split_indices.npz', allow_pickle=False) as d:
        val = d['val_idx'].copy()
        assert not np.intersect1d(val,d['test_idx']).size
        assert not np.intersect1d(val,d['train_idx']).size
    # Read the existing table, select ONLY original validation rows for the demo.
    path = data/'datasense_1sec_cleaned.parquet'
    frame = pd.read_parquet(path, columns=list(dict.fromkeys(cols+['label1','label2','timestamp_start','timestamp_end','device_mac'])))
    assert len(val)==34079 and len(np.unique(val))==len(val)
    frame = frame.iloc[val].copy().reset_index(drop=True)
    frame['source_row'] = val
    frame['capture_time'] = pd.to_datetime(frame['timestamp_start'], format='mixed', utc=True, errors='raise')
    assert frame['capture_time'].notna().all()
    frame['label2'] = frame['label2'].astype(str)
    assert set(frame['label2']) == set(classes)
    assert np.array_equal(frame['label1'].astype(str).eq('attack'), frame['label2'].ne('benign'))
    return assets, frame


def predict(assets, raw):
    """Return both independent predictions; ground-truth metadata is never passed in."""
    raw = np.asarray(raw, dtype=np.float32)
    assert raw.ndim == 2 and raw.shape[1] == len(assets['columns'])
    b, m = assets['binary'], assets['multi']
    bx = np.ascontiguousarray(b['prep'].transform(raw)[:,b['idx']],dtype=np.float32)
    mx = np.ascontiguousarray(m['prep'].transform(raw)[:,m['idx']],dtype=np.float32)
    bp = b['model'].predict_proba(bx)[:,1]
    mp = m['model'].predict_proba(mx)
    # Exactly the same decision rules as Notebook 11.
    return bp, (bp>0.5).astype(int), mp.argmax(axis=1), mp.max(axis=1)


def prepare_replay(frame, mode, seed, per_class=12, start=0, count=300):
    if mode=='showcase':
        # Deliberately class-balanced sample, not representative of field prevalence.
        parts=[g.sample(n=min(per_class,len(g)),random_state=seed) for _,g in frame.groupby('label2',sort=True)]
        chosen=pd.concat(parts)
    else:
        chosen=frame.sort_values(['capture_time','source_row']).iloc[start:start+count]
    return chosen.sort_values(['capture_time','source_row']).reset_index(drop=True)


def replay_rows(assets, chosen, start, count):
    rows=[]
    for i in range(start,min(start+count,len(chosen))):
        r=chosen.iloc[i]
        raw=r[assets['columns']].to_numpy(dtype=np.float32).reshape(1,-1)
        t=time.perf_counter_ns()
        bp,b,m,mc=predict(assets,raw)
        elapsed=(time.perf_counter_ns()-t)/1e6
        pred=assets['classes'][int(m[0])]
        truth=str(r['label2']); alert=bool(b[0]); multi_alert=pred!='benign'
        rows.append({'Sequence':i+1,'Source_row':int(r['source_row']), 'Capture_time_UTC':r['capture_time'].isoformat(),
                     'Device':str(r['device_mac']), 'Binary_alert':alert,'Attack_score':float(bp[0]),
                     'Multi_prediction':pred,'Multi_confidence':float(mc[0]),'Disagreement':alert!=multi_alert,
                     'Truth':truth,'Binary_correct':alert==(truth!='benign'),'Multi_correct':pred==truth,
                     'Two_model_latency_ms':elapsed})
    return rows


def main():
    import streamlit as st
    st.set_page_config(page_title='IIoT IDS | DataSense 2025',page_icon='🛡️',layout='wide')
    st.title('Industrial IoT Intrusion Detection')
    st.caption('DataSense 2025  •  Extra Trees + Optimized XGBoost  •  1-second feature windows  •  Offline replay')
    st.warning('Simulation only: original validation feature rows are replayed, not captured from a live network. Replay pacing is artificial. No packets are transmitted, and no device is controlled.')
    @st.cache_resource
    def cached_assets():
        return load_assets()
    try:
        assets, frame=cached_assets()
    except Exception as e:
        st.error(f'Cannot load project artifacts: {e}'); st.exception(e); st.stop()
    st.sidebar.header('Replay configuration')
    mode_label=st.sidebar.radio('Replay mode',['Class showcase (balanced)','Chronological validation subset'])
    mode='showcase' if mode_label.startswith('Class') else 'chronological'
    if mode=='showcase':
        per_class=st.sidebar.slider('Windows per class',5,50,12)
        seed=st.sidebar.number_input('Sample seed',min_value=0,max_value=1000000,value=42,step=1)
        start=0; count=0
        st.sidebar.caption('Deliberately balanced; not a real-world attack rate or a new test result.')
    else:
        count=st.sidebar.slider('Number of windows',50,1000,300,50)
        start=st.sidebar.number_input('Start position (time-sorted)',min_value=0,max_value=len(frame)-count,value=0,step=1)
        seed=42; per_class=12
        st.sidebar.caption('Sorted validation subset; gaps and multiple devices may occur.')
    chosen=prepare_replay(frame,mode,int(seed),per_class,int(start),count)
    key=(mode,int(seed),per_class,int(start),count)
    if st.session_state.get('replay_key')!=key:
        st.session_state.replay_key=key; st.session_state.events=[]
    def reset(): st.session_state.events=[]
    st.sidebar.button('Reset replay',on_click=reset)
    show_truth=st.sidebar.checkbox('Show ground truth & errors',value=True)
    st.sidebar.markdown('**Model decision**\n\nBinary: attack score > 0.5. Multiclass: highest class score. Independent models; disagreement is not suppressed.')
    with st.expander('Model details and selected features'):
        st.write('Both models use saved training-time preprocessing and their own 15 selected features. No fitting takes place.')
        st.dataframe(pd.DataFrame({'Binary Top15':assets['binary']['features'],'Multi Top15':assets['multi']['features']}),hide_index=True,use_container_width=True)
    # Warm up both models once per session (not included in timing).
    if not st.session_state.get('warm'):
        predict(assets,chosen.iloc[:1][assets['columns']].to_numpy(dtype=np.float32))
        st.session_state.warm=True
    progress=st.progress(len(st.session_state.events)/len(chosen), text=f'{len(st.session_state.events)} / {len(chosen)} windows')
    c1,c2,c3,c4=st.columns(4)
    step=c1.button('Next window',disabled=len(st.session_state.events)>=len(chosen))
    ten=c2.button('Next 10',disabled=len(st.session_state.events)>=len(chosen))
    auto=c3.button('Replay 20 windows',disabled=len(st.session_state.events)>=len(chosen))
    pace=c4.selectbox('Replay pace (seconds/window)',[0.1,0.25,0.5,1.0],index=1)
    live=st.empty()
    def render():
        events=pd.DataFrame(st.session_state.events)
        with live.container():
            if events.empty:
                st.info('Select Next window or Replay 20 windows to start. No predictions have been generated yet.')
                return
            n=len(events); alerts=int(events.Binary_alert.sum()); disagreement=int(events.Disagreement.sum())
            a,b,c,d=st.columns(4)
            a.metric('Processed',f'{n:,}'); b.metric('Binary alerts',f'{alerts:,}'); c.metric('Disagreements',f'{disagreement:,}'); d.metric('Dual-model P95',f'{events.Two_model_latency_ms.quantile(.95):.3f} ms')
            last=events.iloc[-1]
            if bool(last.Binary_alert): st.error(f"ALERT  •  Binary score {last.Attack_score:.4f}  •  Multiclass: {last.Multi_prediction} ({last.Multi_confidence:.2%})")
            else: st.success(f"BENIGN (binary)  •  score {last.Attack_score:.4f}  •  Multiclass: {last.Multi_prediction} ({last.Multi_confidence:.2%})")
            if bool(last.Disagreement): st.warning('Binary and multiclass disagree on whether the current window is an attack.')
            st.caption(f"Source capture: {last.Capture_time_UTC}  |  Device: {last.Device}")
            left,right=st.columns(2)
            with left:
                st.subheader('Binary attack score')
                plot=events.set_index('Sequence')[['Attack_score']].assign(Threshold=0.5)
                st.line_chart(plot)
            with right:
                st.subheader('Multiclass predictions')
                st.bar_chart(events.Multi_prediction.value_counts().reindex(assets['classes'],fill_value=0))
            if show_truth:
                tp=int((events.Binary_alert & events.Truth.ne('benign')).sum()); fp=int((events.Binary_alert & events.Truth.eq('benign')).sum()); fn=int((~events.Binary_alert & events.Truth.ne('benign')).sum())
                a,b,c,d=st.columns(4); a.metric('Replay binary accuracy',f'{events.Binary_correct.mean():.1%}'); b.metric('Replay multi accuracy',f'{events.Multi_correct.mean():.1%}'); c.metric('False alerts',fp); d.metric('Missed attack windows',fn)
                st.caption(f'True attack alerts: {tp}. Replay-only descriptive metrics; do not report as held-out test results.')
            st.subheader('Recent windows')
            cols=['Sequence','Capture_time_UTC','Device','Binary_alert','Attack_score','Multi_prediction','Multi_confidence','Disagreement','Two_model_latency_ms']
            if show_truth: cols+=['Truth','Binary_correct','Multi_correct']
            st.dataframe(events[cols].tail(20).iloc[::-1],hide_index=True,use_container_width=True)
            st.caption('Latency includes numeric preprocessing and both CPU model predictions; excludes packet capture, window assembly, UI rendering and replay sleep. Scores are not calibrated probabilities.')
    if auto:
        for _ in range(min(20,len(chosen)-len(st.session_state.events))):
            st.session_state.events.extend(replay_rows(assets,chosen,len(st.session_state.events),1))
            progress.progress(len(st.session_state.events)/len(chosen),text=f'{len(st.session_state.events)} / {len(chosen)} windows')
            render(); time.sleep(pace)
    elif step or ten:
        st.session_state.events.extend(replay_rows(assets,chosen,len(st.session_state.events),1 if step else 10))
        progress.progress(len(st.session_state.events)/len(chosen),text=f'{len(st.session_state.events)} / {len(chosen)} windows')
    render()
    if st.session_state.events:
        export=pd.DataFrame(st.session_state.events)
        export.insert(0,'Replay_mode',mode)
        export.insert(1,'Source_split','original_validation')
        if not show_truth: export=export.drop(columns=['Truth','Binary_correct','Multi_correct'])
        st.download_button('Download replay log (CSV)',export.to_csv(index=False).encode('utf-8-sig'),file_name='12_ids_replay_log.csv',mime='text/csv')

if __name__=='__main__':
    main()
