from flask import Flask, request,render_template
import pickle
import numpy as np
import pandas as pd

model=pickle.load(open('breast_cancer_model.pkl', 'rb'))
app=Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predic():
    feautr=request.form['feature']
    feature_list=feautr.split(',')
    np_feasture=np.asarray(feature_list,dtype=np.float32).reshape(1,-1)
    pred=model.predict(np_feasture)
    output=["cancerous" if pred[0]==1 else "not cancerous"]
    return render_template('index.html', message=output)
#python main
if __name__=='__main__':
    app.run(debug=True)