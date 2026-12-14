"""FakeGuard — Fake Job Detection | Rakshitha S | U03HC23S0065 | Bangalore University"""
import os,sys,traceback
sys.path.insert(0,os.path.dirname(__file__))
from flask import Flask,render_template,request,jsonify

app=Flask(__name__)
app.config['MAX_CONTENT_LENGTH']=32*1024*1024
app.secret_key='fakeguard-2024'
for d in ('models','dataset','uploads'):
    os.makedirs(os.path.join(os.path.dirname(__file__),d),exist_ok=True)

@app.route('/')
def home(): return render_template('index.html')

@app.route('/api/train',methods=['POST'])
def api_train():
    try:
        from modules.data import load_dataset,get_stats
        from modules.nlp  import preprocess_df
        from modules.ml   import fit_vec,transform,train_models
        df=load_dataset(); dfp=preprocess_df(df)
        v=fit_vec(dfp['processed_text'].tolist())
        X=transform(dfp['processed_text'].tolist(),v); y=dfp['fraudulent'].values
        res=train_models(X,y); res['ds']=get_stats(df)
        return jsonify({'ok':True,'results':res})
    except Exception as e: return jsonify({'ok':False,'error':str(e),'trace':traceback.format_exc()})

@app.route('/api/predict',methods=['POST'])
def api_predict():
    try:
        d=request.get_json()
        from modules.ml import predict
        r=predict(title=d.get('title',''),description=d.get('description',''),
                  requirements=d.get('requirements',''),company=d.get('company',''),salary=d.get('salary',''))
        if 'error' in r: return jsonify({'ok':False,'error':r['error']})
        return jsonify({'ok':True,'result':r})
    except Exception as e: return jsonify({'ok':False,'error':str(e)})

@app.route('/api/predict-text',methods=['POST'])
def api_predict_text():
    try:
        text=(request.get_json() or {}).get('text','')
        from modules.ml import predict_text
        r,it=predict_text(text)
        if 'error' in r: return jsonify({'ok':False,'error':r['error']})
        return jsonify({'ok':True,'result':r,'itype':it})
    except Exception as e: return jsonify({'ok':False,'error':str(e)})

@app.route('/api/analyze-url',methods=['POST'])
def api_url():
    try:
        url=(request.get_json() or {}).get('url','')
        from modules.url_check import analyze_url
        r=analyze_url(url)
        if 'error' in r: return jsonify({'ok':False,'error':r['error']})
        return jsonify({'ok':True,'result':r})
    except Exception as e: return jsonify({'ok':False,'error':str(e),'trace':traceback.format_exc()})

@app.route('/api/charts',methods=['GET'])
def api_charts():
    try:
        from modules.data import load_dataset
        from modules.nlp  import preprocess_df
        from modules.ml   import fit_vec,transform,load_vec,train_models,load_model,_eval,generate_analytics
        from sklearn.model_selection import train_test_split
        df=load_dataset(); dfp=preprocess_df(df)
        v=load_vec() or fit_vec(dfp['processed_text'].tolist())
        X=transform(dfp['processed_text'].tolist(),v); y=dfp['fraudulent'].values
        nb=load_model('nb'); lr=load_model('lr')
        if not nb or not lr:
            res=train_models(X,y); nb_m,lr_m=res['nb'],res['lr']; nb=load_model('nb'); lr=load_model('lr')
        else:
            _,Xt,_,yt=train_test_split(X,y,test_size=0.25,stratify=y,random_state=42)
            nb_m=_eval(nb,Xt,yt,'Naive Bayes'); lr_m=_eval(lr,Xt,yt,'Logistic Regression')
        charts=generate_analytics(df,nb_m,lr_m,nb_model=nb,lr_model=lr,vec=v,X=X,y=y)
        return jsonify({'ok':True,'charts':charts,'nb':nb_m,'lr':lr_m})
    except Exception as e: return jsonify({'ok':False,'error':str(e),'trace':traceback.format_exc()})

@app.route('/api/upload-text',methods=['POST'])
def api_upload_text():
    try:
        from modules.ml import save_upload,read_text,predict_text
        f=request.files.get('file')
        if not f: return jsonify({'ok':False,'error':'No file'})
        path,name=save_upload(f); text,err=read_text(path)
        if err: return jsonify({'ok':False,'error':err})
        r,it=predict_text(text)
        if 'error' in r: return jsonify({'ok':False,'error':r['error']})
        return jsonify({'ok':True,'result':r,'itype':it,'filename':name,'preview':text[:300]})
    except Exception as e: return jsonify({'ok':False,'error':str(e)})

@app.route('/api/batch',methods=['POST'])
def api_batch():
    try:
        from modules.ml import save_upload,read_csv,predict_batch
        f=request.files.get('file')
        if not f: return jsonify({'ok':False,'error':'No file'})
        path,name=save_upload(f); df,err=read_csv(path)
        if err: return jsonify({'ok':False,'error':err})
        dfr,err=predict_batch(df)
        if err: return jsonify({'ok':False,'error':err})
        fk=int((dfr['prediction']==1).sum()); rk=int((dfr['prediction']==0).sum())
        prev=dfr[['title','result','fake_probability']].head(10).fillna('').to_dict(orient='records')
        return jsonify({'ok':True,'total':len(dfr),'fake':fk,'real':rk,'preview':prev,'filename':name})
    except Exception as e: return jsonify({'ok':False,'error':str(e)})

@app.route('/api/status')
def api_status():
    md=os.path.join(os.path.dirname(__file__),'models')
    ex=lambda n:os.path.exists(os.path.join(md,n+'.pkl'))
    return jsonify({'nb':ex('nb'),'lr':ex('lr'),'best':ex('best'),'vec':ex('vec')})

if __name__=='__main__':
    print('\n'+'='*50)
    print('  🛡️  FakeGuard — http://127.0.0.1:5000')
    print('='*50+'\n')
    app.run(debug=True,port=5000,use_reloader=False)
