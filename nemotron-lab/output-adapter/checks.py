from engine import Engine,load
import time,json,re
cases=[
('Exact answer only. What is 17 times 23?',r'391'),
('Return only valid JSON with one key n equal to the number of vowels in maple.',r'\{\s*"n"\s*:\s*2\s*\}'),
('Convert 3.5 hours to minutes. Reply with the number alone.',r'210'),
('Output just the IATA code for San Francisco International Airport.',r'SFO'),
('Extract the invoice ID only from this text: Paid USD 900 on March 5. Ref INV-8317. Thank you.',r'INV-8317'),
('What does this Python print? print(sum(i*i for i in range(5))) Give just the integer.',r'30'),
('In one sentence, what is selection bias?',None),
('Rewrite politely and briefly: I need those numbers by noon.',None),
('Give two different reasons a predictive model may fail after deployment.',None),
('Show a Python function that returns the median of a list and raises ValueError for empty input.',None)]
cases+=[
 ('Translate "The meeting starts at noon" into French. Return one sentence.',None),
 ('I have a file with 200 rows and remove 18 duplicates. Reply with just the remaining row count.',r'182'),
 ('Reply with only the sorted list in JSON: 8, 11, 3.',r'\[\s*3,\s*8,\s*11\s*\]'),
 ('Convert 0.0045 to basis points. Give only the number.',r'45'),
 ('How many seconds are in 90 minutes? Number only.',r'5400'),
 ('Which is larger, 9.11 or 9.9? Just the number.',r'9\.9'),
 ('What is the capital of Lebanon? City only.',r'(?i)beirut'),
 ('Draft a two-sentence follow-up asking a printer whether the quote includes delivery. Do not invent a deadline.',None),
 ('Explain why a churn predictor need not reveal a cause of churn. Give a counterexample.',None),
 ('Suggest two ways to prevent training data from leaking into a time series backtest.',None),
 ('Write a SQL query counting distinct user_id per day in events(day,user_id). Return only SQL.',None),
 ('How can I tell if a trial lift is practically meaningful? Give two checks.',None)]
