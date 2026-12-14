import os,re,joblib,io,base64
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes    import MultinomialNB
from sklearn.linear_model   import LogisticRegression
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_val_score
from sklearn.metrics import (accuracy_score,precision_score,recall_score,
                              f1_score,roc_auc_score,confusion_matrix,classification_report)
from werkzeug.utils import secure_filename

BASE =os.path.dirname(os.path.dirname(__file__))
MDIR =os.path.join(BASE,'models')
UDIR =os.path.join(BASE,'uploads')
VPATH=os.path.join(MDIR,'vec.pkl')
os.makedirs(MDIR,exist_ok=True); os.makedirs(UDIR,exist_ok=True)

plt.rcParams.update({
    'figure.facecolor':'#07090f','axes.facecolor':'#0f1824',
    'axes.edgecolor':'#1e3050','text.color':'#e2e8f0',
    'axes.labelcolor':'#94a3b8','xtick.color':'#94a3b8','ytick.color':'#94a3b8',
    'grid.color':'#1e3050','grid.linestyle':'--','grid.alpha':0.4,
    'legend.facecolor':'#1e293b','legend.edgecolor':'#334155',
})
C=dict(fake='#ef4444',real='#22c55e',blue='#3b82f6',purple='#8b5cf6',
       cyan='#06b6d4',orange='#f97316',yellow='#eab308',green='#22c55e',
       red='#ef4444',pink='#ec4899',teal='#14b8a6')

def _b64(fig):
    buf=io.BytesIO()
    fig.savefig(buf,format='png',bbox_inches='tight',dpi=118,facecolor=fig.get_facecolor())
    buf.seek(0); d=base64.b64encode(buf.read()).decode(); plt.close(fig); return d

# ── TF-IDF ────────────────────────────────────────────────────
def fit_vec(texts):
    v=TfidfVectorizer(max_features=5000,ngram_range=(1,2),sublinear_tf=True,min_df=1,strip_accents='unicode')
    v.fit(texts); joblib.dump(v,VPATH); return v
def load_vec(): return joblib.load(VPATH) if os.path.exists(VPATH) else None
def transform(texts,v): return v.transform(texts)
def vec_stats(v): return dict(vocab=len(v.vocabulary_),max_f=v.max_features,ngram=str(v.ngram_range))
def top_words(v,model,label=1,n=12):
    try:
        names=v.get_feature_names_out()
        if hasattr(model,'feature_log_prob_'):
            lp=model.feature_log_prob_[label]; idx=np.argsort(lp)[-n:][::-1]
            return [(names[i],round(float(np.exp(lp[i])),4)) for i in idx]
        if hasattr(model,'coef_'):
            c=model.coef_[0]; idx=np.argsort(c)[-n:][::-1] if label==1 else np.argsort(c)[:n]
            return [(names[i],round(float(abs(c[i])),4)) for i in idx]
    except: pass
    return []

# ── Training ──────────────────────────────────────────────────
def _save(m,n): joblib.dump(m,os.path.join(MDIR,n+'.pkl'))
def load_model(n):
    p=os.path.join(MDIR,n+'.pkl'); return joblib.load(p) if os.path.exists(p) else None

def _eval(model,Xt,yt,name):
    yp=model.predict(Xt)
    try: auc=round(roc_auc_score(yt,model.predict_proba(Xt)[:,1])*100,2)
    except: auc=0.0
    cr=classification_report(yt,yp,target_names=['Real','Fake'],output_dict=True,zero_division=0)
    return dict(name=name,accuracy=round(accuracy_score(yt,yp)*100,2),
                precision=round(precision_score(yt,yp,zero_division=0)*100,2),
                recall=round(recall_score(yt,yp,zero_division=0)*100,2),
                f1=round(f1_score(yt,yp,zero_division=0)*100,2),
                auc=auc,cm=confusion_matrix(yt,yp).tolist(),report=cr)

def train_models(X,y):
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.25,stratify=y,random_state=42)
    nb=MultinomialNB(alpha=0.5); nb.fit(Xtr,ytr); _save(nb,'nb')
    nb_m=_eval(nb,Xte,yte,'Naive Bayes')
    try: nb_m['cv']=round(cross_val_score(nb,X,y,cv=StratifiedKFold(3),scoring='f1').mean()*100,2)
    except: nb_m['cv']=nb_m['f1']
    lr=LogisticRegression(C=1.0,max_iter=2000,class_weight='balanced',random_state=42)
    lr.fit(Xtr,ytr); _save(lr,'lr')
    lr_m=_eval(lr,Xte,yte,'Logistic Regression')
    try: lr_m['cv']=round(cross_val_score(lr,X,y,cv=StratifiedKFold(3),scoring='f1').mean()*100,2)
    except: lr_m['cv']=lr_m['f1']
    best='lr' if lr_m['f1']>=nb_m['f1'] else 'nb'
    _save(lr if best=='lr' else nb,'best')
    return dict(nb=nb_m,lr=lr_m,best=best,tr=int(len(ytr)),te=int(len(yte)))

# ── Prediction ─────────────────────────────────────────────────
FLAGS=[
    (r'(earn|make)\s*[\₹\$]\s*\d+.*?(day|week|hour|month)','Unrealistic earning claim'),
    (r'\b(bank\s+account|account\s+number|ifsc)\b','Requests bank account details'),
    (r'\b(ssn|pan\s+card|aadhaar|aadhar)\b','Requests government ID numbers'),
    (r'\b(western\s+union|bitcoin|wire\s+transfer)\b','Suspicious payment method'),
    (r'(registration|activation|processing|security)\s*(fee|charge|deposit|cost)','Upfront fee requested'),
    (r'no\s+(experience|qualification|degree|interview)\s*(needed|required)','No barrier to entry'),
    (r'(guaranteed|100\s*%|assured)\s*(income|salary|pay)','Guaranteed income promise'),
    (r'\b(urgent|immediate)\b.{0,25}\b(hiring|join|vacancy)\b','Fake urgency language'),
    (r'(work\s+from\s+home).{0,40}(earn|\₹|\$|\d{3,})','WFH income promise'),
    (r'(whatsapp|telegram)\s*(group|number|us|me)','Recruiting via messaging app'),
    (r'(refundable|money\s+back)\s*(deposit|fee)','Fake refund promise'),
]
def get_flags(t): tl=t.lower(); return [l for p,l in FLAGS if re.search(p,tl)]
def itype(t):
    tl=t.lower()
    if any(k in tl for k in ('offer letter','pleased to offer','joining date')): return 'offer_letter'
    if any(k in tl for k in ('subject:','dear ','from:','regards,')): return 'email'
    return 'job_description'
def _risk(fp):
    if fp>=70: return 'HIGH','#ef4444'
    if fp>=40: return 'MEDIUM','#f59e0b'
    return 'LOW','#22c55e'

def predict(title='',description='',requirements='',company='',salary=''):
    from modules.nlp import preprocess,combine
    model=load_model('best'); vec=load_vec()
    if not model or not vec: return {'error':'Model not trained. Please train first.'}
    row=dict(title=title,description=description,requirements=requirements,
             company_profile=company,salary_range=salary)
    X=vec.transform([preprocess(combine(row))])
    pred=int(model.predict(X)[0]); proba=model.predict_proba(X)[0]
    fp=round(float(proba[1])*100,2); rp=round(float(proba[0])*100,2)
    flags=get_flags(' '.join([title,description,requirements,salary]))
    r,rc=_risk(fp)
    return dict(prediction='FAKE' if pred==1 else 'REAL',is_fake=pred==1,
                fake_pct=fp,real_pct=rp,confidence=round(float(max(proba))*100,2),
                risk=r,risk_color=rc,flags=flags,flag_count=len(flags),
                processed=preprocess(combine(row))[:150])

def predict_text(text):
    lines=text.strip().split('\n')
    r=predict(title=lines[0][:100] if lines else '',description=text)
    return r,itype(text)

def predict_batch(df):
    from modules.nlp import preprocess_df
    model=load_model('best'); vec=load_vec()
    if not model or not vec: return None,'Not trained'
    dfp=preprocess_df(df); X=vec.transform(dfp['processed_text'])
    preds=model.predict(X); proba=model.predict_proba(X)[:,1]
    out=df.copy(); out['prediction']=preds
    out['fake_probability']=np.round(proba*100,1)
    out['result']=out['prediction'].map({0:'REAL',1:'FAKE'})
    return out,None

# ═══════════════════════════════════════════════════════════════
#   ANALYTICS CHARTS
# ═══════════════════════════════════════════════════════════════

# 1. Job Risk Distribution ─────────────────────────────────────
def ch_risk_dist(model, vec, df):
    """Risk buckets: How the ML model scored every job posting."""
    from modules.nlp import preprocess_df
    dfp=preprocess_df(df); X=vec.transform(dfp['processed_text'])
    proba=model.predict_proba(X)[:,1]*100
    low=int((proba<40).sum()); med=int(((proba>=40)&(proba<70)).sum()); high=int((proba>=70).sum())

    fig,(a1,a2)=plt.subplots(1,2,figsize=(11,4))
    # Risk bucket bar
    cats=['Low Risk\n(0–40% fake)','Medium Risk\n(40–70% fake)','High Risk\n(70–100% fake)']
    clrs=[C['real'],C['yellow'],C['red']]
    bars=a1.bar(cats,[low,med,high],color=clrs,edgecolor='#07090f',width=0.5)
    for b,n in zip(bars,[low,med,high]):
        a1.text(b.get_x()+b.get_width()/2,b.get_height()+.05,str(n),
                ha='center',va='bottom',color='white',fontsize=14,fontweight='bold')
    a1.set_ylabel('Number of Jobs',fontsize=11)
    a1.set_title('ML Job Risk Level Distribution',color='white',fontsize=14,fontweight='bold')
    a1.spines['top'].set_visible(False); a1.spines['right'].set_visible(False)
    # Confidence histogram
    rp=proba[dfp['fraudulent'].values==0]; fp=proba[dfp['fraudulent'].values==1]
    a2.hist(rp,bins=10,alpha=0.75,color=C['real'],label='Real Jobs',edgecolor='#07090f')
    a2.hist(fp,bins=10,alpha=0.75,color=C['fake'],label='Fake Jobs',edgecolor='#07090f')
    a2.axvline(x=50,color=C['yellow'],linewidth=2,linestyle='--',label='50% Decision Line')
    a2.set_xlabel('ML Fake Probability Score (%)',fontsize=11)
    a2.set_ylabel('Job Count',fontsize=11)
    a2.set_title('Model Confidence Per Job',color='white',fontsize=14,fontweight='bold')
    a2.legend(labelcolor='white',fontsize=10)
    a2.spines['top'].set_visible(False); a2.spines['right'].set_visible(False)
    plt.tight_layout(); return _b64(fig)

# 2. Detection Results ─────────────────────────────────────────
def ch_detection(model, vec, df):
    """Grouped bar + donut: How many real/fake jobs did ML correctly find?"""
    from modules.nlp import preprocess_df
    dfp=preprocess_df(df); X=vec.transform(dfp['processed_text'])
    y=dfp['fraudulent'].values; yp=model.predict(X)
    tp=int(((yp==1)&(y==1)).sum()); tn=int(((yp==0)&(y==0)).sum())
    fp2=int(((yp==1)&(y==0)).sum()); fn=int(((yp==0)&(y==1)).sum())

    fig,(a1,a2)=plt.subplots(1,2,figsize=(11,4))
    groups=['Fake Jobs','Real Jobs']; x=np.arange(2); w=0.32
    b1=a1.bar(x-w/2,[tp,tn],w,label='Correctly Found',color=[C['red'],C['green']],edgecolor='#07090f')
    b2=a1.bar(x+w/2,[fn,fp2],w,label='Missed / Wrong',color=['#7f1d1d','#166534'],edgecolor='#07090f',alpha=0.8)
    for b in list(b1)+list(b2):
        if b.get_height()>0:
            a1.text(b.get_x()+b.get_width()/2,b.get_height()+.04,str(int(b.get_height())),
                    ha='center',va='bottom',color='white',fontsize=12,fontweight='bold')
    a1.set_xticks(x); a1.set_xticklabels(groups,fontsize=12)
    a1.set_title('How Many Jobs Did ML Detect?',color='white',fontsize=13,fontweight='bold')
    a1.legend(labelcolor='white',fontsize=10)
    a1.spines['top'].set_visible(False); a1.spines['right'].set_visible(False)

    total=tp+tn+fp2+fn; acc=round((tp+tn)/max(total,1)*100,1)
    a2.pie([tn,tp,fp2+fn],
           labels=[f'Real ✓\n{tn}',f'Fake ✓\n{tp}',f'Errors\n{fp2+fn}'],
           colors=[C['green'],C['red'],'#4b5563'],
           startangle=90,autopct='%1.0f%%',pctdistance=0.72,
           textprops={'color':'#e2e8f0','fontsize':11},
           wedgeprops={'edgecolor':'#07090f','linewidth':2})
    a2.set_title(f'ML Overall Accuracy: {acc}%',color='white',fontsize=14,fontweight='bold')
    plt.tight_layout(); return _b64(fig)

# 3. Algorithm Comparison ──────────────────────────────────────
def ch_algo_compare(nb_m, lr_m):
    """Bar chart + pie: which algorithm is most used / best."""
    keys=['accuracy','precision','recall','f1','auc']
    labels=['Accuracy','Precision','Recall','F1-Score','AUC-ROC']
    nb_v=[nb_m.get(k,0) for k in keys]; lr_v=[lr_m.get(k,0) for k in keys]
    x=np.arange(len(labels)); w=0.32

    fig,(a1,a2)=plt.subplots(1,2,figsize=(12,4))
    b1=a1.bar(x-w/2,nb_v,w,label='Naive Bayes',color=C['blue'],edgecolor='#07090f')
    b2=a1.bar(x+w/2,lr_v,w,label='Logistic Regression',color=C['purple'],edgecolor='#07090f')
    for bs,vs in [(b1,nb_v),(b2,lr_v)]:
        for b,v in zip(bs,vs):
            a1.text(b.get_x()+b.get_width()/2,b.get_height()+.4,f'{v:.0f}%',
                    ha='center',va='bottom',color='white',fontsize=9,fontweight='bold')
    a1.set_xticks(x); a1.set_xticklabels(labels,fontsize=10); a1.set_ylim(0,118)
    a1.set_ylabel('Score (%)',fontsize=11)
    a1.set_title('Algorithm Performance: NB vs LR',color='white',fontsize=13,fontweight='bold')
    a1.legend(labelcolor='white',fontsize=10)
    a1.spines['top'].set_visible(False); a1.spines['right'].set_visible(False)

    nb_avg=np.mean(nb_v); lr_avg=np.mean(lr_v)
    best_lbl='Logistic Regression' if lr_avg>=nb_avg else 'Naive Bayes'
    best_clr=C['purple'] if lr_avg>=nb_avg else C['blue']
    a2.pie([lr_avg,nb_avg],
           labels=[f'Logistic Reg\n({lr_avg:.1f}%)',f'Naive Bayes\n({nb_avg:.1f}%)'],
           colors=[C['purple'],C['blue']],startangle=90,autopct='%1.1f%%',
           textprops={'color':'#e2e8f0','fontsize':11},
           wedgeprops={'edgecolor':'#07090f','linewidth':2})
    a2.set_title(f'Most Accurate: {best_lbl}',color=best_clr,fontsize=13,fontweight='bold')
    plt.tight_layout(); return _b64(fig)

# 4. ROC Curve ────────────────────────────────────────────────
def ch_roc(nb_model, lr_model, X, y):
    from sklearn.metrics import roc_curve,auc as auc_fn
    _,Xt,_,yt=train_test_split(X,y,test_size=0.25,stratify=y,random_state=42)
    fig,ax=plt.subplots(figsize=(7,5))
    for model,name,color in [(nb_model,'Naive Bayes',C['blue']),(lr_model,'Logistic Regression',C['purple'])]:
        try:
            proba=model.predict_proba(Xt)[:,1]; fpr,tpr,_=roc_curve(yt,proba); a=auc_fn(fpr,tpr)
            ax.plot(fpr,tpr,color=color,lw=2.5,label=f'{name} (AUC={a:.3f})')
        except: pass
    ax.plot([0,1],[0,1],'--',color=C['orange'],lw=1.5,label='Random Classifier')
    ax.fill_between([0,1],[0,1],alpha=0.04,color=C['orange'])
    ax.set_xlabel('False Positive Rate',fontsize=11); ax.set_ylabel('True Positive Rate',fontsize=11)
    ax.set_title('ROC Curve — Algorithm Separation Ability',color='white',fontsize=13,fontweight='bold')
    ax.legend(labelcolor='white',fontsize=11)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    plt.tight_layout(); return _b64(fig)

# 5. Confusion Matrices ───────────────────────────────────────
def ch_cm(cm_data, name, color):
    fig,ax=plt.subplots(figsize=(5,4))
    sns.heatmap(np.array(cm_data),annot=True,fmt='d',ax=ax,
                xticklabels=['Real','Fake'],yticklabels=['Real','Fake'],
                cbar=False,linewidths=2,linecolor='#07090f',
                annot_kws={'size':16,'weight':'bold'},cmap='Blues')
    try:
        fills=['#22c55e33','#ef444433','#f9731633','#22c55e55']
        for p,f in zip(ax.patches,fills): p.set_facecolor(f)
    except: pass
    ax.set_xlabel('Predicted',fontsize=11); ax.set_ylabel('Actual',fontsize=11)
    ax.set_title(f'Confusion Matrix — {name}',color=color,fontsize=13,fontweight='bold')
    plt.tight_layout(); return _b64(fig)

# 6. Feature Importance ───────────────────────────────────────
def ch_features(model, vec, top_n=18):
    try:
        names=vec.get_feature_names_out()
        if hasattr(model,'coef_'):
            c=model.coef_[0]
            idx=list(np.argsort(c)[-top_n//2:][::-1])+list(np.argsort(c)[:top_n//2])
            vals=[c[i] for i in idx]; lbls=[names[i] for i in idx]
        elif hasattr(model,'feature_log_prob_'):
            diff=model.feature_log_prob_[1]-model.feature_log_prob_[0]
            idx=list(np.argsort(diff)[-top_n//2:][::-1])+list(np.argsort(diff)[:top_n//2])
            vals=[diff[i] for i in idx]; lbls=[names[i] for i in idx]
        else: return None
        colors=[C['red'] if v>0 else C['green'] for v in vals]
        fig,ax=plt.subplots(figsize=(9,7))
        y=np.arange(len(lbls))
        ax.barh(y,vals,color=colors,edgecolor='#07090f',alpha=0.88)
        ax.set_yticks(y); ax.set_yticklabels(lbls,fontsize=10); ax.invert_yaxis()
        ax.axvline(x=0,color='#475569',linewidth=1.5,linestyle='--')
        ax.set_xlabel('Feature Weight  (red → FAKE  |  green ← REAL)',fontsize=11)
        ax.set_title('What the ML Model Learned: Words that Indicate FAKE vs REAL',
                     color='white',fontsize=13,fontweight='bold')
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=C['red'],label='→ Predicts FAKE'),
                           Patch(color=C['green'],label='← Predicts REAL')],labelcolor='white',fontsize=10)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        plt.tight_layout(); return _b64(fig)
    except: return None

# 7. Platform Fraud Rate ──────────────────────────────────────
def ch_platform(df):
    if 'platform' not in df.columns: return None
    ps=df.groupby('platform').agg(total=('fraudulent','count'),fake=('fraudulent','sum')).reset_index()
    ps['real']=ps['total']-ps['fake']
    ps['rate']=(ps['fake']/ps['total']*100).round(1)
    ps=ps.sort_values('rate',ascending=False)
    clrs={'telegram':'#0088cc','instagram':'#e1306c','youtube':'#ff0000',
          'whatsapp':'#25d366','facebook':'#1877f2','company_website':'#22c55e','other':'#94a3b8'}
    colors=[clrs.get(p,'#94a3b8') for p in ps['platform']]
    fig,(a1,a2)=plt.subplots(1,2,figsize=(11,4))
    bars=a1.bar(ps['platform'],ps['rate'],color=colors,edgecolor='#07090f',width=0.55)
    for b,r in zip(bars,ps['rate']):
        a1.text(b.get_x()+b.get_width()/2,b.get_height()+0.5,f'{r}%',
                ha='center',va='bottom',color='white',fontsize=11,fontweight='bold')
    a1.set_ylim(0,115); a1.set_ylabel('Fraud Rate (%)',fontsize=11)
    a1.set_title('Fraud Rate by Platform',color='white',fontsize=13,fontweight='bold')
    a1.spines['top'].set_visible(False); a1.spines['right'].set_visible(False)
    plt.setp(a1.get_xticklabels(),rotation=15,fontsize=9)
    x=np.arange(len(ps)); w=0.35
    a2.bar(x-w/2,ps['fake'],w,label='Fake',color=C['fake'],edgecolor='#07090f')
    a2.bar(x+w/2,ps['real'],w,label='Real',color=C['real'],edgecolor='#07090f')
    a2.set_xticks(x); a2.set_xticklabels(ps['platform'],rotation=15,fontsize=9)
    a2.set_title('Job Count by Platform',color='white',fontsize=13,fontweight='bold')
    a2.legend(labelcolor='white',fontsize=10)
    a2.spines['top'].set_visible(False); a2.spines['right'].set_visible(False)
    plt.tight_layout(); return _b64(fig)

# 8. Word frequency ───────────────────────────────────────────
def ch_words(texts, label, color, n=14):
    words=[w for t in texts if isinstance(t,str) for w in t.split() if len(w)>2]
    if not words: return None
    freq=Counter(words).most_common(n)
    if not freq: return None
    ws,fs=zip(*freq)
    fig,ax=plt.subplots(figsize=(9,5))
    ax.barh(np.arange(len(ws)),fs,color=color,alpha=0.85,edgecolor='#07090f')
    ax.set_yticks(np.arange(len(ws))); ax.set_yticklabels(ws,fontsize=11)
    ax.invert_yaxis(); ax.set_xlabel('Frequency',fontsize=11)
    ax.set_title(f'Top Keywords — {label} Job Postings',color=color,fontsize=13,fontweight='bold')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    plt.tight_layout(); return _b64(fig)

# ── MASTER ───────────────────────────────────────────────────
def generate_analytics(df,nb_m,lr_m,nb_model=None,lr_model=None,vec=None,X=None,y=None):
    from modules.nlp import preprocess_df
    fk=int(df['fraudulent'].sum()); rk=len(df)-fk
    dfp=preprocess_df(df)
    ft=dfp[dfp['fraudulent']==1]['processed_text'].tolist()
    rt=dfp[dfp['fraudulent']==0]['processed_text'].tolist()
    best=lr_model if (lr_m.get('f1',0)>=nb_m.get('f1',0)) else nb_model
    charts=dict(
        algo_compare = ch_algo_compare(nb_m,lr_m),
        cm_nb        = ch_cm(nb_m['cm'],'Naive Bayes',C['blue']),
        cm_lr        = ch_cm(lr_m['cm'],'Logistic Regression',C['purple']),
        platform     = ch_platform(df),
        fake_words   = ch_words(ft,'Fake',C['fake']),
        real_words   = ch_words(rt,'Real',C['real']),
    )
    if nb_model and lr_model and vec is not None and X is not None and y is not None:
        charts['risk_dist'] = ch_risk_distribution_simple(nb_m,lr_m)
        charts['detection'] = ch_detection(best,vec,df)
        charts['roc']       = ch_roc(nb_model,lr_model,X,y)
        charts['features']  = ch_features(best,vec)
    return charts

def ch_risk_distribution_simple(nb_m, lr_m):
    """Simple risk summary chart based on model metrics."""
    fig,(a1,a2)=plt.subplots(1,2,figsize=(11,4))
    # Real vs Fake found
    nb_tp=nb_m['cm'][1][1] if len(nb_m['cm'])>1 else 0
    nb_tn=nb_m['cm'][0][0] if len(nb_m['cm'])>0 else 0
    lr_tp=lr_m['cm'][1][1] if len(lr_m['cm'])>1 else 0
    lr_tn=lr_m['cm'][0][0] if len(lr_m['cm'])>0 else 0
    x=np.arange(2); w=0.32
    b1=a1.bar(x-w/2,[nb_tn,nb_tp],w,label='Naive Bayes',color=C['blue'],edgecolor='#07090f')
    b2=a1.bar(x+w/2,[lr_tn,lr_tp],w,label='Logistic Reg',color=C['purple'],edgecolor='#07090f')
    for bs in [b1,b2]:
        for b in bs:
            if b.get_height()>0:
                a1.text(b.get_x()+b.get_width()/2,b.get_height()+.04,str(int(b.get_height())),
                        ha='center',va='bottom',color='white',fontsize=12,fontweight='bold')
    a1.set_xticks(x); a1.set_xticklabels(['Real Jobs\nCorrectly Found','Fake Jobs\nCorrectly Found'],fontsize=11)
    a1.set_title('Jobs Correctly Detected by Each Algorithm',color='white',fontsize=13,fontweight='bold')
    a1.legend(labelcolor='white',fontsize=10)
    a1.spines['top'].set_visible(False); a1.spines['right'].set_visible(False)

    # Risk gauge
    best_acc=max(nb_m['accuracy'],lr_m['accuracy'])
    best_f1 =max(nb_m['f1'],lr_m['f1'])
    best_rec=max(nb_m['recall'],lr_m['recall'])
    cats=['Accuracy','F1-Score','Recall\n(Fake Detection)']
    vals=[best_acc,best_f1,best_rec]
    bar_clrs=[C['blue'],C['purple'],C['red']]
    bars2=a2.bar(cats,vals,color=bar_clrs,edgecolor='#07090f',width=0.45)
    for b,v in zip(bars2,vals):
        a2.text(b.get_x()+b.get_width()/2,b.get_height()+0.5,f'{v:.1f}%',
                ha='center',va='bottom',color='white',fontsize=13,fontweight='bold')
    a2.set_ylim(0,115); a2.set_title('Best Model Performance Scores',color='white',fontsize=13,fontweight='bold')
    a2.spines['top'].set_visible(False); a2.spines['right'].set_visible(False)
    plt.tight_layout(); return _b64(fig)

# ── Upload helpers ─────────────────────────────────────────────
def save_upload(f):
    fn=secure_filename(f.filename); ts=datetime.now().strftime('%Y%m%d_%H%M%S')
    path=os.path.join(UDIR,f'{ts}_{fn}'); f.save(path); return path,fn

def read_csv(path):
    import pandas as _pd
    try:    df=_pd.read_csv(path,encoding='utf-8',on_bad_lines='skip')
    except: df=_pd.read_csv(path,encoding='latin-1',on_bad_lines='skip')
    rename={}
    for col in df.columns:
        cl=col.lower().strip().replace(' ','_')
        if cl in ('fraudulent','label','fake','is_fake','target'): rename[col]='fraudulent'
        elif cl in ('title','job_title','position'):               rename[col]='title'
        elif cl in ('description','job_description','desc','text'):rename[col]='description'
        elif cl in ('requirements','requirement','qualifications'): rename[col]='requirements'
        elif cl in ('company','company_profile','employer'):        rename[col]='company_profile'
    df.rename(columns=rename,inplace=True)
    if 'description' not in df.columns:
        tc=[c for c in df.columns if df[c].dtype==object]
        if tc: df['description']=df[tc[0]]
    if 'fraudulent' not in df.columns: df['fraudulent']=-1
    import pandas as _p2
    df['fraudulent']=_p2.to_numeric(df['fraudulent'],errors='coerce').fillna(-1).astype(int)
    return df,None

def read_text(path):
    for enc in ('utf-8','latin-1','cp1252'):
        try:
            with open(path,'r',encoding=enc) as f: return f.read(),None
        except: continue
    return None,'Cannot decode file'
