import re
from collections import Counter

STOPWORDS = {
    'i','me','my','we','our','you','your','he','him','his','she','her','it','its',
    'they','them','their','what','which','who','this','that','these','those','am',
    'is','are','was','were','be','been','being','have','has','had','do','does','did',
    'a','an','the','and','but','if','or','as','of','at','by','for','with','into',
    'through','before','after','to','from','up','down','in','out','on','off','over',
    'under','then','here','there','when','where','why','how','all','both','more',
    'most','other','some','no','not','only','same','so','than','too','very','can',
    'will','just','should','now','also','may','might','must','would','could',
    'get','got','like','want','make','made','go','know','see','look','use','find',
    'give','tell','work','call','ask','seem','feel','become','keep','let',
}

LEMMA = {
    'running':'run','runs':'run','earning':'earn','earned':'earn','earns':'earn',
    'hiring':'hire','hired':'hire','working':'work','worked':'work','sending':'send',
    'sent':'send','paying':'pay','paid':'pay','joining':'join','required':'require',
    'needed':'need','guaranteed':'guarantee','registered':'register','activated':'activate',
    'urgently':'urgent','immediately':'immediate','companies':'company','employees':'employee',
    'workers':'worker','applications':'application','qualifications':'qualification',
    'experiences':'experience','skills':'skill','requirements':'requirement',
    'positions':'position','candidates':'candidate','opportunities':'opportunity',
}


class Stemmer:
    S2=[('ational','ate'),('tional','tion'),('enci','ence'),('anci','ance'),
        ('izer','ize'),('alism','al'),('iveness','ive'),('fulness','ful'),
        ('ousness','ous'),('aliti','al'),('iviti','ive'),('biliti','ble')]
    S3=[('icate','ic'),('ative',''),('alize','al'),('iciti','ic'),('ical','ic'),('ful',''),('ness','')]
    S4=['al','ance','ence','er','ic','able','ible','ant','ement','ment','ent','ou','ism','ate','iti','ous','ive','ize']
    def _c(self,w,i):
        if w[i] in 'aeiou': return False
        if w[i]=='y': return i==0 or not self._c(w,i-1)
        return True
    def _m(self,w):
        i=n=0
        while i<len(w) and self._c(w,i): i+=1
        while i<len(w):
            while i<len(w) and not self._c(w,i): i+=1
            while i<len(w) and self._c(w,i): i+=1
            n+=1
        return n
    def _v(self,w): return any(not self._c(w,i) for i in range(len(w)))
    def stem(self,word):
        if len(word)<=2: return word
        w=word.lower()
        if w.endswith('sses'): w=w[:-2]
        elif w.endswith('ies'): w=w[:-2]
        elif w.endswith('s') and not w.endswith('ss'): w=w[:-1]
        if w.endswith('eed') and self._m(w[:-3])>0: w=w[:-1]
        elif w.endswith('ed') and self._v(w[:-2]): w=w[:-2]
        elif w.endswith('ing') and self._v(w[:-3]): w=w[:-3]
        if w.endswith('y') and len(w)>2 and self._c(w,-2): w=w[:-1]+'i'
        for s,r in self.S2:
            if w.endswith(s) and self._m(w[:-len(s)])>0: w=w[:-len(s)]+r; break
        for s,r in self.S3:
            if w.endswith(s) and self._m(w[:-len(s)])>0: w=w[:-len(s)]+r; break
        for s in self.S4:
            if w.endswith(s) and self._m(w[:-len(s)])>1: w=w[:-len(s)]; break
        if w.endswith('e') and self._m(w[:-1])>1: w=w[:-1]
        return w if w else word

_st = Stemmer()

def clean(t):
    if not isinstance(t,str): return ''
    t=t.lower()
    t=re.sub(r'<[^>]+>|http\S+|www\S+|\S+@\S+\.\S+',' ',t)
    t=re.sub(r'[^a-z\s]',' ',t)
    return re.sub(r'\s+',' ',t).strip()

def preprocess(text):
    tk=[w for w in clean(text).split() if len(w)>=2]
    tk=[t for t in tk if t not in STOPWORDS]
    tk=[LEMMA.get(t,t) for t in tk]
    tk=[_st.stem(t) for t in tk]
    return ' '.join(tk)

def combine(row):
    return ' '.join(str(row.get(c,'')).strip()
                    for c in ('title','company_profile','description','requirements','salary_range')
                    if str(row.get(c,'')).strip())

def preprocess_df(df):
    df=df.copy().fillna('')
    df['combined_text']=df.apply(combine,axis=1)
    df['processed_text']=df['combined_text'].apply(preprocess)
    return df

def preprocess_stats(df, custom=''):
    dfp=preprocess_df(df)
    bef=dfp['combined_text'].apply(lambda x:len(x.split())).mean()
    aft=dfp['processed_text'].apply(lambda x:len(x.split())).mean()
    res=dict(avg_before=round(bef,1),avg_after=round(aft,1),
             reduction=round((1-aft/max(bef,1))*100,1))
    if custom:
        c=clean(custom); tk=[w for w in c.split() if len(w)>=2]
        sw=[t for t in tk if t not in STOPWORDS]
        lm=[LEMMA.get(t,t) for t in sw]; st=[_st.stem(t) for t in lm]
        res.update(custom_before=custom,custom_after=' '.join(st),
                   steps=dict(cleaned=c[:200],tokenized=tk[:20],
                               stopwords=sw[:20],lemmatized=lm[:20],stemmed=st[:20]))
    return res
