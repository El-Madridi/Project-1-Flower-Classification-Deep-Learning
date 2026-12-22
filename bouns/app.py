"""Flower Intelligence â€” checkpoint-only bonus application."""
import sys, json, gc, time, io
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st
import torch
import torch.nn.functional as F
import torchvision.transforms.v2 as T
from matplotlib import colormaps
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import common as C
ART = ROOT / 'artifacts'
NAMES = ['Custom CNN', 'VGG16', 'ResNet50', 'GoogLeNet']
st.set_page_config(page_title='Flower Intelligence', page_icon='ðŸŒ¸', layout='wide')
st.markdown('''<style>
.block-container{max-width:1450px;padding-top:2rem;padding-bottom:3rem}
.hero{background:linear-gradient(115deg,#102c29,#17654d 70%,#367d67);border:1px solid #78bda855;border-radius:24px;padding:32px;color:#fff;margin-bottom:24px}
.hero h1{font-size:2.6rem;color:white;margin:0;padding:0;letter-spacing:-1px}.hero p{color:#d4eee4;margin:8px 0 0}.eyebrow{font-size:12px;letter-spacing:3px;color:#b5e8d2;font-weight:700}
[data-testid="stMetric"]{border:1px solid #7b9e8d55;border-radius:16px;padding:18px;background:#6c9c8110}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:18px}
.stButton button,.stDownloadButton button{border-radius:12px;font-weight:600}
</style>''', unsafe_allow_html=True)

def read_json(name):
    return json.loads((ART/name).read_text(encoding='utf-8-sig'))

def sync(device):
    if device.type=='cuda': torch.cuda.synchronize(device)

def run_model(name, image, device_name, explain=False, repeats=1):
    device=torch.device(device_name)
    model=None; x=None; logits=None; activation={}; hook=None
    try:
        if device.type=='cuda':
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        best=read_json('best_models.json')[name]
        checkpoint=ART/'runs'/best['run']/'best.pt'
        if not checkpoint.is_file(): raise FileNotFoundError(f'Missing trained checkpoint: {checkpoint}')
        start=time.perf_counter()
        if best['arch']=='custom':
            model=C.CustomCNN(dropout=best.get('dropout',0.3))
            stats=read_json('dataset_stats.json')['dataset']; mean,std=stats['mean'],stats['std']
        else:
            model,_=C.build_pretrained(best['arch'],pretrained=False)
            mean,std=C.IMAGENET_MEAN,C.IMAGENET_STD
        model=C.load_best(model,best['run'],torch.device('cpu')).to(device).eval()
        sync(device); load_ms=(time.perf_counter()-start)*1000
        tf=T.Compose([T.Resize((C.IMG_SIZE,C.IMG_SIZE),antialias=True),T.ToDtype(torch.float32,scale=True),T.Normalize(mean,std)])
        x=tf(torch.from_numpy(np.array(image.convert('RGB'),copy=True)).permute(2,0,1)).unsqueeze(0).to(device)
        with torch.inference_mode():
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                model(x); sync(device); start=time.perf_counter()
                for _ in range(repeats): logits=model(x)
                sync(device); elapsed=(time.perf_counter()-start)*1000/repeats
            probs=logits.float().softmax(1)[0].cpu().numpy()
        if len(probs)!=104 or not np.isfinite(probs).all(): raise ValueError('Invalid classifier output')
        result=dict(probs=probs,load_ms=load_ms,ms=elapsed,params=sum(p.numel() for p in model.parameters()),peak_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None,run=best['run'])
        if explain:
            # Select the final spatial convolution and differentiate the predicted logit.
            layer_name,layer=[(n,m) for n,m in model.named_modules() if isinstance(m,torch.nn.Conv2d)][-1]
            def capture(_m,_i,out): activation['value']=out
            hook=layer.register_forward_hook(capture)
            with torch.enable_grad():
                x=x.detach().requires_grad_(True); logits=model(x); idx=int(logits.argmax(1).item())
                a=activation['value']; g=torch.autograd.grad(logits[0,idx],a)[0]
                cam=(g.mean((2,3),keepdim=True)*a).sum(1,keepdim=True).relu()
                cam=F.interpolate(cam,size=(C.IMG_SIZE,C.IMG_SIZE),mode='bilinear',align_corners=False)[0,0]
                cam=cam/(cam.max()+1e-8); cam=cam.detach().cpu().numpy()
                result.update(cam=cam,layer=layer_name,cam_class=idx,cam_score=float(logits.softmax(1)[0,idx].detach().cpu()))
            del a,g,cam
        return result
    finally:
        if hook is not None: hook.remove()
        activation.clear(); del model,x,logits; gc.collect()
        if device.type=='cuda': torch.cuda.empty_cache()

def ensemble(image,device):
    best=read_json('best_models.json'); variant=read_json('final_summary.json')['best_variant']
    names=NAMES[1:] if variant=='soft_pretrained' else NAMES
    results={n:run_model(n,image,device) for n in names}; p=np.stack([r['probs'] for r in results.values()])
    if variant=='weighted_soft_all': score=np.average(p,axis=0,weights=[best[n]['val_acc'] for n in names])
    elif variant=='hard_all': score=np.bincount(p.argmax(1),minlength=104)+.001*p.mean(0)
    elif variant in ('soft_all','soft_pretrained'): score=p.mean(0)
    else: raise ValueError(f'Unknown saved ensemble rule: {variant}')
    return dict(probs=score/score.sum(),ms=sum(r['ms'] for r in results.values()),load_ms=sum(r['load_ms'] for r in results.values()),run=variant,individual={n:C.CLASS_NAMES[int(r['probs'].argmax())] for n,r in results.items()})

def image_input(key):
    upload=st.file_uploader('Upload a flower image',type=['jpg','jpeg','png','webp'],key=key)
    samples=sorted(p for p in (ROOT/'my_images').glob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png','.webp'))
    sample=st.selectbox('Or choose a project sample',[None]+samples,format_func=lambda p:p.name if p else 'Select sample',key=key+'sample')
    source=upload or sample
    if source is None: return None
    try:
        with Image.open(source) as im: return ImageOps.exif_transpose(im).convert('RGB')
    except Exception as e: st.error(f'Cannot open image: {e}'); return None

def png(im):
    b=io.BytesIO(); im.save(b,format='PNG'); return b.getvalue()

st.markdown('<div class="hero"><div class="eyebrow">COMPUTER VISION / DEEP LEARNING</div><h1>Flower Intelligence</h1><p>104 flower species Â· trained neural networks Â· visual explainability</p></div>',unsafe_allow_html=True)
main,nav=st.columns([4,1],gap='large')
with nav:
    with st.container(border=True):
        st.subheader('Workspace')
        page=st.radio('Select a module',['01 Â· Classification','02 Â· GPU & Resources','03 Â· Grad-CAM'],label_visibility='collapsed')
        st.divider(); st.caption('COMPUTE ENGINE')
        cuda=torch.cuda.is_available()
        device=st.selectbox('Device',['cuda','cpu'] if cuda else ['cpu'])
        st.caption(torch.cuda.get_device_name(0) if cuda else 'CPU execution')
        st.caption('Saved checkpoints â€¢ No retraining')
with main:
    if page.startswith('01'):
        st.header('Flower classification'); st.caption('Identify a flower using a trained CNN or the validation-selected ensemble.')
        a,b=st.columns(2)
        with a:
            image=image_input('class'); model=st.selectbox('Model',['ResNet50','CNN Ensemble','Custom CNN','VGG16','GoogLeNet'])
            if image is not None: st.image(image,caption='Input image',width='stretch')
            go=st.button('Classify flower',type='primary',disabled=image is None,width='stretch')
        with b:
            if go:
                try:
                    with st.spinner('Running trained modelâ€¦'):
                        r=ensemble(image,device) if model=='CNN Ensemble' else run_model(model,image,device)
                    st.session_state['classification']=(r,model,device)
                except Exception as e: st.session_state.pop('classification',None); st.error(str(e))
            if 'classification' in st.session_state:
                r,m,d=st.session_state['classification']; top=np.argsort(-r['probs'])[:5]
                st.caption(f'Last result Â· {m} Â· {d}'); st.metric('Predicted species',C.CLASS_NAMES[top[0]].title()); st.metric('Top score',f"{r['probs'][top[0]]:.2%}")
                st.subheader('Top 5 predictions')
                for i in top: st.progress(float(r['probs'][i]),text=f"{C.CLASS_NAMES[i].title()} â€” {r['probs'][i]:.2%}")
                st.caption(f"Warm forward: {r['ms']:.2f} ms Â· Model load: {r['load_ms']:.0f} ms. Scores are not calibrated confidence.")
                if 'individual' in r: st.json(r['individual'],expanded=False)
                st.download_button('Export predictions',pd.DataFrame({'species':[C.CLASS_NAMES[i] for i in top],'score':r['probs'][top]}).to_csv(index=False),'predictions.csv','text/csv')
            else: st.info('Choose an image and classify to see predictions.')
    elif page.startswith('02'):
        st.header('Model & GPU resources'); st.caption('Saved test results and a separate live hardware benchmark.')
        try:
            df=pd.read_csv(ART/'test_results.csv'); df['Accuracy (%)']=df.accuracy*100; df['Macro F1 (%)']=df.macro_f1*100
            a,b,c=st.columns(3); a.metric('Best test accuracy',f'{df.accuracy.max():.2%}'); b.metric('Best model',str(df.loc[df.accuracy.idxmax(),'model'])); c.metric('Evaluated models',len(df))
            cols=['model','Accuracy (%)','Macro F1 (%)','ms_per_image','params_M','train_min']; st.dataframe(df[cols].round(3),hide_index=True,width='stretch')
            a,b=st.columns(2)
            with a: st.subheader('Test accuracy'); st.bar_chart(df.set_index('model')['Accuracy (%)'])
            with b: st.subheader('Recorded latency'); st.bar_chart(df.set_index('model')['ms_per_image'])
            st.caption('Recorded latency protocols differ: ensemble time is estimated and Qwen uses mixed hardware. Parameter counts and training times follow the saved evaluation.')
            st.download_button('Export saved comparison',df.to_csv(index=False),'model_comparison.csv','text/csv')
        except Exception as e: st.error(f'Saved results unavailable: {e}')
        st.divider(); st.subheader('Live benchmark'); st.caption('One model at a time, three warm timed forwards, FP16 autocast on CUDA; peak PyTorch allocated memory excludes other processes.')
        chosen=st.multiselect('Models',NAMES,default=NAMES); image=image_input('bench')
        if st.button('Run live benchmark',type='primary',disabled=not chosen or image is None):
            rows=[]
            for name in chosen:
                try:
                    with st.spinner(f'Benchmarking {name}â€¦'): r=run_model(name,image,device,repeats=3)
                    rows.append(dict(model=name,device=device,forward_ms=r['ms'],load_ms=r['load_ms'],parameters=r['params'],peak_gpu_mib=r['peak_mib']))
                except Exception as e: st.error(f'{name}: {e}')
            st.session_state['bench']=rows
        if st.session_state.get('bench'):
            live=pd.DataFrame(st.session_state['bench']); st.dataframe(live.round(3),hide_index=True); st.bar_chart(live.set_index('model')['forward_ms']); st.download_button('Export live benchmark',live.to_csv(index=False),'live_benchmark.csv','text/csv')
    else:
        st.header('Grad-CAM explainability'); st.caption('Visualize the spatial features supporting the predicted class.')
        image=image_input('cam'); model=st.selectbox('Explain model',['ResNet50','Custom CNN','VGG16','GoogLeNet'])
        if st.button('Generate Grad-CAM',type='primary',disabled=image is None):
            try:
                with st.spinner('Computing class gradientsâ€¦'): r=run_model(model,image,device,explain=True)
                base=image.resize((C.IMG_SIZE,C.IMG_SIZE)); heat=Image.fromarray((colormaps['jet'](r['cam'])[...,:3]*255).astype('uint8')); overlay=Image.blend(base,heat,.45)
                st.session_state['cam_result']=(base,heat,overlay,r['cam_class'],r['cam_score'],r['layer'],model)
            except Exception as e: st.session_state.pop('cam_result',None); st.error(str(e))
        if st.session_state.get('cam_result') is not None:
            base,heat,overlay,idx,score,layer,m=st.session_state['cam_result']; st.metric('Explained class',C.CLASS_NAMES[idx].title(),f'{score:.2%} model score'); st.caption(f'{m} Â· Target layer: {layer} Â· FP32 explanation')
            a,b,c=st.columns(3); a.image(base,caption='Model input',width='stretch'); b.image(heat,caption='Grad-CAM heatmap',width='stretch'); c.image(overlay,caption='Activation overlay',width='stretch')
            st.download_button('Download overlay',png(overlay),'gradcam.png','image/png'); st.caption('Warmer regions contribute positively to the selected class score; this is not a segmentation mask or proof of causality.')
        elif image is not None: st.image(image,width=300)


