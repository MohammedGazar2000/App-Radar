import os
import pandas as pd
import streamlit as st
from src.scraper import search_apps,fetch_reviews
from src.features import build_features,single_features,INPUTS,KEYWORDS
from src.modeling import train_and_compare
from src.report import summary_table,gemini_report

st.set_page_config(page_title='App Radar | رادار التطبيقات',page_icon='📡',layout='wide')
st.markdown('<style>[data-testid="stMainBlockContainer"], [data-testid="stSidebar"] {direction:rtl;text-align:right;} [data-testid="stDataFrame"] {direction:ltr;} </style>',unsafe_allow_html=True)
st.title('📡 رادار التطبيقات')
st.caption('تحليل مراجعات Google Play ومقارنة المنافسين | نسخة تعليمية متقدمة')
@st.cache_data(ttl=900,show_spinner=False)
def cached_search(q,lang,country): return search_apps(q,lang,country)
@st.cache_data(ttl=900,show_spinner=False)
def cached_reviews(app,count,lang,country): return fetch_reviews(app,count,lang,country)
with st.sidebar:
    st.header('الإعدادات')
    lang=st.selectbox('لغة المتجر',['ar','en'])
    country=st.text_input('رمز الدولة (حرفان)','sa').strip().lower()
    count=st.slider('التعليقات لكل تطبيق',100,1000,300,100)
    st.caption('لغة المتجر لا تضمن لغة كل تعليق. جمع البيانات غير رسمي وقد يتعطل.')
    if st.button('مسح الجلسة'):
        st.session_state.clear(); st.rerun()
with st.form('search'):
    query=st.text_input('ابحث عن أي تطبيق أو منافس',placeholder='Talabat')
    submitted=st.form_submit_button('بحث')
if submitted and query.strip():
    try:
        results=cached_search(query,lang,country)
        pool=st.session_state.setdefault('pool',{})
        pool.update({a['appId']:a for a in results if a.get('appId')})
        if not results: st.warning('لا توجد نتائج.')
    except Exception: st.error('تعذر البحث في المتجر. تحقق من الاتصال والإعدادات.')
pool=st.session_state.get('pool',{})
if pool:
    label=lambda k: f"{pool[k].get('title',k)} — {k}"
    main=st.selectbox('التطبيق الرئيسي',list(pool),format_func=label)
    others=st.multiselect('المنافسون (حتى 4)',[k for k in pool if k!=main],format_func=label,max_selections=4)
    if st.button('جمع البيانات وتشغيل التحليل',type='primary'):
        st.session_state.pop('analysis',None); st.session_state.pop('report',None)
        frames=[]; failures=[]
        with st.spinner('جمع البيانات وتدريب النماذج...'):
            for k in [main]+others:
                try:
                    frame=cached_reviews(pool[k],count,lang,country)
                    if frame.empty: failures.append(label(k))
                    else: frames.append(frame)
                except Exception: failures.append(label(k))
            if failures: st.warning('لم يتم جمع بيانات: '+ '، '.join(failures))
            if frames:
                data=build_features(pd.concat(frames,ignore_index=True))
                if not data.empty and main in data.app_id.values:
                    state=dict(data=data,main=main,failures=failures)
                    try: state['training']=train_and_compare(data)
                    except ValueError as e: st.warning(str(e))
                    st.session_state['analysis']=state
                else: st.error('لا توجد بيانات صالحة للتطبيق الرئيسي.')
            else: st.error('تعذر جمع التعليقات.')
state=st.session_state.get('analysis')
if not state: st.stop()
data=state['data']; summary=summary_table(data); main_id=state['main']
st.caption('النتائج أدناه تخص آخر تحليل ناجح، وليس الاختيارات التي لم تُشغّل بعد.')
if state['failures']: st.warning('بعض التطبيقات غير متاحة في هذه العينة.')
problems=pd.DataFrame({cat:data.groupby('app_name').problem_types.apply(lambda x:x.str.contains(cat,regex=False).sum()) for cat in KEYWORDS})
tabs=st.tabs(['نظرة عامة','الشكاوى والاتجاهات','تقييم النماذج','اختبار تعليق','التقرير والتصدير'])
with tabs[0]:
    a,b,c=st.columns(3); a.metric('التعليقات',len(data)); b.metric('متوسط التقييم',f'{data.score.mean():.2f}'); c.metric('نسبة التقييمات المنخفضة',f'{data.is_critical.mean():.1%}')
    st.dataframe(summary.drop(columns='app_id').rename(columns={'app_name':'التطبيق','reviews':'عدد التعليقات','rating':'متوسط التقييم','critical':'تعليقات منخفضة','critical_rate':'النسبة'}),hide_index=True)
    st.bar_chart(summary.set_index('app_name').critical_rate)
    st.caption('تعريف الحرج: تقييم نجمتين أو أقل، وليس إثباتاً مستقلاً لخطورة العطل.')
with tabs[1]:
    st.subheader('تكرار فئات المشكلات (مطابقة كلمات)'); st.dataframe(problems); st.bar_chart(problems)
    dated = data.dropna(subset=['at']).copy()
    dated['at'] = pd.to_datetime(dated['at'], errors='coerce')
    dated['day'] = dated['at'].dt.date
    if not dated.empty: st.line_chart(dated.groupby(['day','app_name']).is_critical.mean().unstack())
    st.caption('النسب اليومية قد تعتمد على عينات صغيرة، وتصنيف الكلمات قد يلتقط سياقاً غير سلبي.')
    st.dataframe(data[data.is_critical==1][['app_name','content','score','at','problem_types']],hide_index=True)
with tabs[2]:
    if 'training' in state:
        model,name,comparison,metrics,cm=state['training']; st.success('النموذج المختار: '+name)
        st.caption('الاختيار حسب Recall في التحقق المتقاطع على التدريب؛ الاختبار النهائي منفصل.')
        st.dataframe(comparison,hide_index=True); st.dataframe(pd.DataFrame([metrics]),hide_index=True)
        st.dataframe(pd.DataFrame(cm,index=['فعلي عادي','فعلي منخفض'],columns=['متوقع عادي','متوقع منخفض']))
        names=model.named_steps['pre'].get_feature_names_out(); clf=model.named_steps['clf']; weights=abs(clf.coef_[0]) if hasattr(clf,'coef_') else clf.feature_importances_
        st.bar_chart(pd.Series(weights,index=names).nlargest(12))
    else: st.info('البيانات غير كافية للتدريب. زد عدد التعليقات أو اختر تطبيقات أخرى.')
with tabs[3]:
    text=st.text_area('أدخل تعليقاً بالعربية أو الإنجليزية')
    if st.button('تقييم التعليق'):
        if 'training' not in state: st.warning('درّب النموذج أولاً.')
        elif not text.strip(): st.warning('أدخل تعليقاً.')
        else:
            feat=single_features(text)
            if not feat['clean_text']: st.warning('أدخل نصاً عربياً أو إنجليزياً قابلاً للتحليل.')
            else:
                p=state['training'][0].predict_proba(pd.DataFrame([feat])[INPUTS])[0,1]
                st.metric('درجة احتمال التقييم المنخفض',f'{p:.1%}'); st.write('فئات محتملة: '+feat['problem_types']); st.write('أولوية مراجعة مرتفعة' if p>=.7 else 'أولوية متوسطة' if p>=.4 else 'أولوية منخفضة'); st.caption('درجة النموذج ليست احتمالاً معايراً أو ضماناً لخطورة المشكلة.')
with tabs[4]:
    if st.button('إنشاء التقرير'):
        try: key=st.secrets.get('GEMINI_API_KEY',os.getenv('GEMINI_API_KEY','')); model_id=st.secrets.get('GEMINI_MODEL','gemini-3.8-flash')
        except Exception: key=os.getenv('GEMINI_API_KEY',''); model_id=os.getenv('GEMINI_MODEL','gemini-3.8-flash')
        with st.spinner('إعداد التقرير...'): st.session_state['report']=gemini_report(summary,problems,main_id,key,model_id)
    if 'report' in st.session_state:
        report,source=st.session_state['report']; st.caption(source); st.write(report); st.download_button('تحميل التقرير TXT',report,'report.txt')
    st.download_button('تحميل البيانات CSV',data.to_csv(index=False).encode('utf-8-sig'),'reviews.csv','text/csv')
