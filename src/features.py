import re
import pandas as pd
KEYWORDS = {'الأعطال':['crash','freeze','stuck','يعلق','يقفل','توقف','يهنج'], 'الأخطاء':['error','bug','not working','لا يعمل','مش شغال','عطل','خطأ'], 'الحساب':['login','password','otp','تسجيل الدخول','رمز التحقق','الحساب'], 'الدفع':['payment','refund','charged','الدفع','خصم','استرجاع','فلوس'], 'الأداء':['slow','loading','lag','بطيء','بطء','تحميل'], 'التحديث':['update','new version','تحديث']}
NUMERIC = ['text_length','word_count','exclamation_count','critical_keyword_count']
INPUTS = ['clean_text'] + NUMERIC

def clean_text(text):
    text = re.sub(r'https?://\S+|www\.\S+', ' ', str(text).lower())
    text = re.sub(r'[\u0617-\u061a\u064b-\u0652ـ]', '', text)
    text = re.sub('[أإآ]', 'ا', text).replace('ة','ه').replace('ى','ي').replace("'",'')
    return ' '.join(re.sub(r'[^a-z\u0621-\u063a\u0641-\u064a\s]', ' ', text).split())

def categories(clean):
    return [cat for cat, words in KEYWORDS.items() if any(' '+clean_text(w)+' ' in ' '+clean+' ' for w in words)]

def single_features(text):
    clean = clean_text(text)
    return dict(clean_text=clean,text_length=len(text),word_count=len(clean.split()),exclamation_count=text.count('!'),critical_keyword_count=sum(len(re.findall(r'(?<!\w)'+re.escape(clean_text(w))+r'(?!\w)',clean)) for w in {w for ws in KEYWORDS.values() for w in ws}),problem_types='، '.join(categories(clean)) or 'غير محدد')

def build_features(df):
    out=df.copy().dropna(subset=['content','score'])
    out['score']=pd.to_numeric(out.score,errors='coerce')
    out=out[out.score.between(1,5)].drop_duplicates(['app_id','review_id'])
    out=out[out.content.astype(str).str.strip().ne('')].reset_index(drop=True)
    feats=pd.DataFrame([single_features(str(t)) for t in out.content],columns=INPUTS+['problem_types'])
    out=pd.concat([out,feats],axis=1)
    out=out[out.clean_text.ne('')].copy()
    out['is_critical']=(out.score<=2).astype(int)
    out['at']=pd.to_datetime(out.at,errors='coerce')
    return out
