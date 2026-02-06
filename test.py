import pandas as pd
from forest import DecisionTree
# from sklearn.ensemble import RandomForestClassifier
try:
  from svm import SVM
except Exception:
  SVM = None
def whotmodel():
  data =pd.read_csv('data.csv',nrows=10)
  ins = data.drop(columns=['id','Action'])
  outs = data['Action']
  arrs = [val for row in ins.values for val in row]
  tokens  = {v:i for i,v in enumerate(sorted(set(arrs)))}
  outtokens = {v:i for i,v in enumerate(sorted(set(outs.values)))}
  insdata = [[tokens[val] for val in row] for row in ins.values]
  outsdata = [outtokens[val] for val in outs.values]
  newdf = pd.DataFrame(data=insdata,columns=ins.columns)
  newdf.head()
#   outsdata = []
#   for i in outs.values:
#       outsdata.append([outtokens[_] for _ in i])
#   outdf = pd.DataFrame(data=outsdata,columns=outs.columns)
#   outdf.head()
  #model = RandomForest(n_feature=5)
  model = DecisionTree(max_depth=10)
  #model = SVM()
  import numpy as _np
  model.fit(newdf.values, _np.array(outsdata))
  return {'model':model,'tokens':tokens}

mod = whotmodel()
tokens = mod['tokens']
model = mod['model']
def callmodel(cards,played,model1):
  cards.sort()
  card1,card2,card3,card4 = cards
  return model1.predict([[tokens[card1],tokens[card2],tokens[card3],tokens[card4],tokens[played]]])[0]




#print(callmodel(['circle 1','circle 3','triangle 2','whot 20'],'sqaure 2',model))
