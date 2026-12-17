# regex — test

- pipeline: `pipelines/regex_only`, regex: `v1_rules`
- config: `{"scores": {"hard": 1.0, "soft": 0.5}}`
- note: Regex alone, for reference: how much each model adds on top of it.
- tickets with a line: 1705 of 1705 (a ticket without a line counts as nothing redacted)

```
=== regex  |  split test: 1705 tickets  |  threshold 0.5 (from dev (chosen there, applied unchanged))  |  failed 0, missing 0, invalid spans 0
threshold transfer: ok (test macro recall and standalone FPR match dev within sampling noise)
cost/ticket $nan   latency/ticket 0.00s

recall macro  57.0 [55.7–58.3]   micro  32.4 [31.6–33.2]   relaxed macro (≥50% hidden)  62.6 [61.3–64.0]
standalone FPR   0.1 [0.1–0.2] (within the 1% budget)
safe tickets (PII tickets with no leak) 46/1367 =   3.4 [2.5–4.3]   clean tickets with any redaction 70/338   redaction precision  96.1 [95.5–96.6]
non-PII tokens 944,518; redacted: spill 487 (0.1%, free), standalone decoy 1,315, standalone other 56
partial AUC (mean recall-within-budget over budgets 0–2%):  54.8 [53.5–56.1]
relaxed partial AUC (mean relaxed macro recall within budget over budgets 0–1%):  57.4 [56.0–59.0]

by gold type      items     recall [95% CI] strict  >=50%  chars values tickets
PERSON_NAME       18830    13.3 [12.9–13.7]   13.3   20.7   20.5    5.3     0.1
INFRASTRUCTURE     3429    87.1 [84.5–89.4]   86.9   87.1   83.9   87.2    85.0
EMAIL               947    91.9 [89.6–94.0]   91.9   91.9   91.7   89.8    88.7
ORGANISATION_ID     935    41.5 [34.6–49.1]   41.5   41.5   38.2   41.9    41.1
ONLINE_ID          1043    25.8 [21.2–30.9]   25.8   25.8   19.7   23.7    20.3
PHONE               749 100.0 [100.0–100.0]   96.8  100.0   99.7  100.0   100.0
FINANCIAL           655    95.9 [92.9–98.4]   95.9   96.2   95.5   96.9    96.8
GOVERNMENT_ID       489    67.3 [60.5–73.9]   67.1   67.3   70.6   68.1    66.0
CREDENTIAL          518    75.5 [70.5–80.7]   75.5   75.5   82.4   77.6    75.1
ADDRESS             496       0.4 [0.0–1.3]    0.4   54.2   42.0    0.3     0.0
DATE_OF_BIRTH       396    28.5 [24.0–33.3]   28.5   28.5   24.8   29.6    28.4
  recall: <= min(2, n/4) letters/digits left visible | strict: none visible | chars: share of letters/digits redacted
  values: every mention of the value protected | tickets: every item of this type in the ticket protected

by predicted type  spans touch PII token prec standalone tok share of loss
PERSON_NAME         3961      99.0       98.9             80           5.8
INFRASTRUCTURE      3378      95.6       96.1            596          43.5
EMAIL                930      93.7       93.7            232          16.9
PHONE                820      99.0       99.1             19           1.4
FINANCIAL            689      94.2       98.0             40           2.9
GOVERNMENT_ID        611      54.2       58.6            309          22.5
CREDENTIAL           444      96.4       97.1             43           3.1
ORGANISATION_ID      392     100.0      100.0              0           0.0
ADDRESS              378      98.7       97.8             31           2.3
DATE_OF_BIRTH        115      98.3       96.3             21           1.5
  touch PII: spans overlapping any gold item | token prec: redacted tokens that are PII or spill

by source (top 15 by loss)  spans touch PII token prec standalone tok
regex:ipv4                    969      84.7       84.7            592
regex:email                   930      93.7       93.7            232
regex:rnokpp                  316      42.7       41.2            193
regex:ua_document_series      130      36.9       49.7             82
regex:ua_name_patronymic     1466      97.3       97.3             78
regex:secret_assignment       126      87.3       90.7             43
regex:payment_card            291      86.3       95.1             40
regex:ua_unzr                  91      81.3       81.3             34
regex:ua_address              342      98.8       97.8             28
regex:date_of_birth           115      98.3       96.3             21
regex:intl_phone               95      96.8       96.7             14
regex:ua_phone_intl           423      98.8       99.5              5
regex:internal_hostname      2409      99.9      100.0              4
regex:en_address               36      97.2       97.4              3
regex:jira_mention           2243     100.0       99.9              2

slice hard: - 32.4% (n=26792)   url 50.0% (n=512)   identifier 0.0% (n=503)   test_data 67.5% (n=425)   url, personal part only 0.0% (n=256)   path 0.0% (n=255)

slice origin: cast 15.3% (n=12575)   model 37.9% (n=9013)   planned 56.3% (n=6899)

slice kind: identifier_name 0.0% (n=592)   path_login 0.0% (n=441)   address 0.0% (n=415)   hostname 100.0% (n=401)   edrpou 98.5% (n=393)   phone 100.0% (n=393)   dob 29.0% (n=365)   email_work 100.0% (n=272)   url_user_id 54.1% (n=259)   iban 100.0% (n=238)   contract 0.0% (n=214)   client_id 0.0% (n=205)   public_ip 100.0% (n=204)   card 100.0% (n=194)   private_ip 100.0% (n=176)   url_uuid 56.0% (n=175)   url_email 54.2% (n=168)   email_personal 100.0% (n=156)   rnokpp 99.0% (n=103)   end_user_ip 100.0% (n=84)   id_card 75.9% (n=79)   test_data_phone 100.0% (n=73)   unzr 100.0% (n=69)   conn_string 100.0% (n=64)   foreign_passport 1.6% (n=64)   ipv6 0.0% (n=62)   driver_licence 0.0% (n=52)   handle 0.0% (n=50)   user_id 8.2% (n=49)   passport_book 95.7% (n=46)   test_data_address 0.0% (n=46)   push_token 17.5% (n=40)   stripe_key 100.0% (n=40)   advertising_id 0.0% (n=38)   test_data_card 100.0% (n=38)   github_token 100.0% (n=37)   gitlab_token 100.0% (n=36)   google_api_key 97.2% (n=36)   telegram_token 97.2% (n=36)   test_data_email_work 100.0% (n=35)   test_data_email_personal 100.0% (n=34)   customer_uuid 29 of 29 missed   imei 15 of 29 missed   test_data_iban 0 of 28 missed   test_data_user_id 28 of 28 missed   bearer 5 of 27 missed   password_prose 7 of 27 missed   test_data_rnokpp 0 of 27 missed   test_data_dob 18 of 25 missed   aws_key 0 of 20 missed   jwt 0 of 20 missed   mac 20 of 20 missed   password_config 15 of 19 missed   slack_webhook 0 of 19 missed   test_data_end_user_ip 0 of 19 missed   test_data_mac 18 of 18 missed   url_login 11 of 18 missed   test_data_id_card 0 of 14 missed   test_data_driver_licence 8 of 8 missed   test_data_handle 7 of 7 missed   test_data_ipv6 6 of 6 missed   test_data_unzr 0 of 5 missed   test_data_passport_book 0 of 4 missed   test_data_customer_uuid 3 of 3 missed   test_data_foreign_passport 3 of 3 missed   test_data_imei 0 of 3 missed   test_data_advertising_id 1 of 1 missed

slice language: uk+en 32.3% (n=17379)   uk 34.6% (n=4061)   uk+ru/surzhyk 32.0% (n=1777)   en+uk 31.5% (n=1379)   uk+ru-quote 31.2% (n=1354)   en 32.6% (n=1296)   ru+en 28.8% (n=1241)

slice generator: gemini 32.4% (n=25789)   claude 32.8% (n=2698)

decoys destroyed (a standalone token redacted; +s = only spill, free), by kind:
unplanned/adjudicated 116/1680   order 0/615   invoice 0/493   datacenter 0/461   order_no 39/431   example_email 0/363   np_branch 0/336   role_email 0/326   doc_placeholder 201/321   txn_id 6/282   phone_mask 0/265   other_date 0/225   company_founded 0/215   hotline 12/197   iban_placeholder 3/178   version 42/175   test_card 0/174   ussd 0/170   unplanned/llm 0/169   unix_ts 0/168   masked_card 0/164   broadcast_mac 0/151   service_account 0/150   test_user 1/144   loopback 0/140   commit_sha 0/134   request_id 0/134   trace_id 0/134   aws_example 0/129   env_ref 0/125   product 0/124   public_dns 0/121   doc_ip 0/119   sample_name 39/115   placeholder 4/105   emulator_imei 36/101   public_site 0/96   company_bot 0/92   cdn_ip 89/89   famous 4/63   common_noun 0/55   unplanned/review_fix 0/3

type confusion (gold -> predicted, top 10): ONLINE_ID->INFRASTRUCTURE 240, ONLINE_ID->FINANCIAL 18, ONLINE_ID->CREDENTIAL 7, ONLINE_ID->ORGANISATION_ID 4, GOVERNMENT_ID->PHONE 1

threshold sweep on this split (^ = threshold used; the best point on test is deliberately not marked)
        t  R mac  R mic  sa FPR  spill   prec   safe
 ^  0.500   57.0   32.4   0.15%  0.05%   96.1    3.4
    1.000   41.3   19.6   0.05%  0.03%   97.0    1.7

calibration (share of predicted spans touching gold PII, by score): 0.5–0.6 92.3% (n=4482)  0.9–1.0 96.4% (n=7236)
candidate ranking (every predicted span; positive = touches gold PII; 11118 pos / 600 neg): ROC AUC  60.0 [56.3–63.8]   average precision  95.9 [95.1–96.6]
```
