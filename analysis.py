"""Run with Python 3.10+ and pandas. Pass the directory containing the three CSVs."""
import json, math, sqlite3, sys
from pathlib import Path
import pandas as pd

root = Path(sys.argv[1] if len(sys.argv)>1 else '.')
db = sqlite3.connect(':memory:')
a = pd.read_csv(root/'Amazon Sale Report.csv',usecols=['Order ID','Status','Fulfilment','Date'])
assert not a.isna().any().any()
a.to_sql('lines',db,index=False)
db.executescript("""
CREATE VIEW orders AS
SELECT "Order ID" AS id, min(Fulfilment) AS route,
       substr(min(Date),1,2) AS month, count(distinct Fulfilment) AS routes,
       min(Status='Cancelled') AS full_cancel, max(Status='Cancelled') AS any_cancel
FROM lines GROUP BY "Order ID";
""")
def query(sql):
    return pd.read_sql_query(sql,db).to_dict('records')

retail=query("""SELECT route, count(*) AS orders, sum(full_cancel) AS cancelled,
sum(any_cancel-full_cancel) AS partial, 100.0*avg(full_cancel) AS rate,
100.0*avg(any_cancel) AS any_rate FROM orders WHERE routes=1 GROUP BY route""")
audit=query("SELECT count(*) AS orders, sum(routes>1) AS mixed FROM orders")
monthly=query("""SELECT month,route,count(*) AS orders,100.0*avg(full_cancel) AS rate
FROM orders WHERE routes=1 GROUP BY month,route ORDER BY month, route""")

t=pd.read_csv(root/'WA_Fn-UseC_-Telco-Customer-Churn.csv')
assert t.customerID.is_unique and t.Churn.isin(['Yes','No']).all()
t['left']=t.Churn.eq('Yes')
t.to_sql('customers',db,index=False)
churn=query("""WITH bands AS (
SELECT CASE WHEN tenure<=3 THEN '00–03' WHEN tenure<=12 THEN '04–12'
WHEN tenure<=24 THEN '13–24' ELSE '25+' END AS months, "left" AS lost
FROM customers WHERE Contract='Month-to-month')
SELECT months,count(*) AS customers,sum(lost) AS churned,100.0*avg(lost) AS rate
FROM bands GROUP BY months ORDER BY months""")

m=pd.read_csv(root/'marketing_campaign_dataset.csv')
assert m.Campaign_ID.is_unique and m.Conversion_Rate.between(0,1).all()
m.to_sql('campaigns',db,index=False)
channels=query("""SELECT Channel_Used AS channel, count(*) AS campaigns,
100*avg(Conversion_Rate) AS rate,
100*avg(CASE WHEN Date<'2021-07-01' THEN Conversion_Rate END) AS h1,
100*avg(CASE WHEN Date>='2021-07-01' THEN Conversion_Rate END) AS h2
FROM campaigns GROUP BY channel ORDER BY rate DESC""")

# Counts from https://github.com/ct627/AB_testing_game (retention tables).
# Optional validation against Kaggle player records if present.
groups=[(44700,20034,8502),(45489,20119,8279)]
if (root/'cookie_cats.csv').exists():
    g=pd.read_csv(root/'cookie_cats.csv')
    assert g.userid.is_unique
    assert g.groupby('version').agg({'userid':'size','retention_1':'sum','retention_7':'sum'}).values.tolist()==[list(x) for x in groups]
experiment=[]
for j in (1,2):
    p,q=[row[j]/row[0] for row in groups]
    se=math.sqrt(p*(1-p)/groups[0][0]+q*(1-q)/groups[1][0])
    experiment.append(dict(control=100*p,treatment=100*q,delta=100*(q-p),
                           low=100*(q-p-1.96*se),high=100*(q-p+1.96*se)))
out=dict(lines=len(a),audit=audit,retail=retail,monthly=monthly,churn=churn,
         total_lost=int(t.left.sum()),channels=channels,groups=groups,experiment=experiment)
print(json.dumps(out,ensure_ascii=False,indent=2))
