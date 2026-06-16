import pickle
import streamlit as st
import os

# resolve paths relative to this script's directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# load model
model = pickle.load(open(os.path.join(BASE_DIR, "resume_model.pkl"), "rb"))

# load vectorizer
tfidf = pickle.load(open(os.path.join(BASE_DIR, "tfidf.pkl"), "rb"))

lb = pickle.load(open(os.path.join(BASE_DIR, "lb.pkl"), "rb"))


import re
import string
import nltk
from nltk.corpus import stopwords

# nltk.download('stopwords')

stop_words = stopwords.words('english')
text1 = 'skills programming languages python pandas numpy scipy scikitlearn matplotlib sql java javascriptjquery machine learning regression svm na bayes knn random forest decision trees boosting techniques cluster analysis word embedding sentiment analysis natural language processing dimensionality reduction topic modelling lda nmf pca neural nets database visualizations mysql sqlserver cassandra hbase elasticsearch djs dcjs plotly kibana matplotlib ggplot tableau others regular expression html css angular logstash kafka python flask git docker computer vision open cv understanding deep learningeducation details data science assurance associate data science assurance associate ernst young llp skill details javascript exprience months jquery exprience months python exprience monthscompany details company ernst young llp description fraud investigations dispute services assurance technology assisted review tar technology assisted review assists accelerating review process run analytics generate reports core member team helped developing automated review platform tool scratch assisting e discovery domain tool implements predictive coding topic modelling automating reviews resulting reduced labor costs time spent lawyers review understand end end flow solution research development classification models predictive analysis mining information present text data worked analyzing outputs precision monitoring entire tool tar assists predictive coding topic modelling evidence following ey standards developed classifier models order identify red flags fraudrelated issues tools technologies python scikitlearn tfidf wordvec docvec cosine similarity na bayes lda nmf topic modelling vader text blob sentiment analysis matplot lib tableau dashboard reporting multiple data science analytic projects usa clients text analytics motor vehicle customer review data received customer feedback survey data past one year performed sentiment positive negative neutral time series analysis customer comments across categories created heat map terms survey category based frequency words extracted positive negative words across survey categories plotted word cloud created customized tableau dashboards effective reporting visualizations chatbot developed user friendly chatbot one products handle simple questions hours operation reservation options chat bot serves entire product related questions giving overview tool via qa platform also give recommendation responses user question build chain relevant answer intelligence build pipeline questions per user requirement asks relevant recommended questions tools technologies python natural language processing nltk spacy topic modelling sentiment analysis word embedding scikitlearn javascriptjquery sqlserver information governance organizations make informed decisions information store integrated information governance portfolio synthesizes intelligence across unstructured data sources facilitates action ensure organizations best positioned counter information risk scan data multiple sources formats parse different file formats extract meta data information push results indexing elastic search created customized interactive dashboards using kibana preforming rot analysis data give information data helps identify content either redundant outdated trivial preforming fulltext search analysis elastic search predefined methods tag pii personally identifiable information social security numbers addresses names etc frequently targeted cyberattacks tools technologies python flask elastic search kibana fraud analytic platform fraud analytics investigative platform review red flag cases fap fraud analytics investigative platform inbuilt case manager suite analytics various erp systems used clients interrogate accounting systems identifying anomalies indicators fraud running advanced analytics tools technologies html javascript sqlserver jquery css bootstrap nodejs djs dcjs'


def preprocess_text(text):

    # 1. lowercase
    text = text.lower()

    # Replace javascript occurrences to avoid confusing with java
    text = text.replace("javascript", " js ")
    text = text.replace("java script", " js ")

    # 2. remove urls
    text = re.sub(
        r'https?://\S+|www\.\S+',
        '',
        text
    )


    # 3. remove hashtags
    text = re.sub(
        r'#\w+',
        '',
        text
    )


    # 4. remove mentions
    text = re.sub(
        r'@\w+',
        '',
        text
    )


    # 5. remove punctuation
    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )


    # 6. remove non english / emoji
    text = re.sub(
        r'[^\x00-\x7f]',
        '',
        text
    )


    # 7. remove numbers (optional)
    text = re.sub(
        r'\d+',
        '',
        text
    )


    # 8. remove extra spaces
    text = re.sub(
        r'\s+',
        ' ',
        text
    ).strip()


    # 9. remove stopwords
    words = text.split()

    result = []

    for word in words:
        if word not in stop_words:
            result.append(word)


    text = " ".join(result)

    return text



vector = tfidf.transform([preprocess_text(text1)])
prediction = model.predict(vector)

print(prediction)
print(type(prediction))
print(lb.inverse_transform(prediction))