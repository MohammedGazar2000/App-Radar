import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from src.features import INPUTS, NUMERIC

def train_and_compare(df):
    # Prevent exact duplicate texts crossing train and test boundaries.
    d=df.drop_duplicates('clean_text')
    if len(d)<40 or d.is_critical.value_counts().reindex([0,1],fill_value=0).min()<10:
        raise ValueError('يلزم 40 تعليقاً فريداً على الأقل و10 تعليقات من كل فئة.')
    Xtr,Xte,ytr,yte=train_test_split(d[INPUTS],d.is_critical,test_size=.25,stratify=d.is_critical,random_state=42)
    models={}; rows=[]
    cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=42)
    for name, clf in [('Logistic Regression',LogisticRegression(max_iter=1000,class_weight='balanced')),('Random Forest',RandomForestClassifier(n_estimators=200,class_weight='balanced',random_state=42,n_jobs=-1))]:
        pre=ColumnTransformer([('text',TfidfVectorizer(ngram_range=(1,2),max_features=4000,token_pattern=r'(?u)\b\w+\b'),'clean_text'),('num',StandardScaler(),NUMERIC)])
        model=Pipeline([('pre',pre),('clf',clf)])
        scores=cross_validate(model,Xtr,ytr,cv=cv,scoring=['recall','f1'])
        models[name]=model
        rows.append(dict(model=name,recall=float(scores['test_recall'].mean()),f1=float(scores['test_f1'].mean())))
    comparison=pd.DataFrame(rows).sort_values(['recall','f1'],ascending=False)
    name=comparison.iloc[0]['model']; model=models[name].fit(Xtr,ytr); p=model.predict(Xte)
    metrics=dict(Accuracy=accuracy_score(yte,p),Precision=precision_score(yte,p,zero_division=0),Recall=recall_score(yte,p,zero_division=0),F1=f1_score(yte,p,zero_division=0))
    return model,name,comparison,metrics,confusion_matrix(yte,p,labels=[0,1])
