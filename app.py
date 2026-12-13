import streamlit as st
from model import generate,fit,evaluate,curve,window_from_curve

st.set_page_config(page_title='RecallWindow ML',layout='wide')
st.title('RecallWindow ML')
st.write('Explore how a constrained ML model draws a recall curve for a fictional practice scenario.')
st.warning('Synthetic teaching model: these scores are not your memory probabilities or a validated study schedule. This does not predict the future, hypnotize, or change time perception.')

@st.cache_resource
def experiment():
    train,y,_=generate();test,truth,groups=generate(100,10041)
    model=fit(train,y)
    return model,evaluate(model,test,truth,groups)

model,(summary,audit)=experiment()
concept=st.text_input('Concept for your rehearsal prompt','Explain a REST API request',max_chars=150)
st.caption('The concept title is used only in the prompt; it is not interpreted by the ML model or saved by the application.')
difficulty=st.slider('Fictional difficulty',0.,1.,.5,.05)
practice=st.slider('Fictional prior practice count',0,10,5)
target=st.slider('Experimental score threshold',.1,.9,.7,.05)
frame=curve(model,difficulty,practice);window=window_from_curve(frame,target)
st.line_chart(frame.set_index('delay_days')[['synthetic_score']])
if window['status']=='not_reached':st.info('No sampled delay meets this threshold, even at 0.25 days. This is not a recommendation to shorten your actual schedule.')
elif window['status']=='range_limit':st.info('The threshold is still met at the 30-day range limit; no later crossing was evaluated.')
else:st.info(f"Last sampled delay meeting the threshold: {window['last_grid_day']:g} days. The crossing lies between grid samples; this is a toy model result, not a recommended review date.")
st.caption('Quarter-day grid from 0.25 to 30 days. Holding other inputs fixed, scores cannot rise with delay or difficulty, and cannot fall with practice count. Those directions are imposed assumptions, not discovered laws about people.')
st.subheader('Optional rehearsal card')
st.write(f'In your own words, explain: {concept.strip() or "your chosen concept"}. Then check your explanation against your own trusted notes and write one question to revisit.')
st.caption('This is a fixed prompt template. No language model, hypnosis, neuroscience intervention, or text comprehension is involved.')
st.download_button('Download this synthetic curve',frame.to_csv(index=False),'recall_curve.csv','text/csv')
with st.expander('Separate-card test evaluation',expanded=True):
    st.dataframe(summary)
    st.download_button('Download test audit',audit.to_csv(index_label='observation_id'),'recall_audit.csv','text/csv')
    st.write('300 fictional training cards × 4 observations; 100 different test cards × 4 observations. No test-card IDs or outcomes enter training. Brier/log loss measure synthetic outcome prediction, not personal learning gains.')
