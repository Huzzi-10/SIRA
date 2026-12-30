"""SIRA: Semantic Interpretation of Rules for Alerts. From a shop owner's sentence (Roman Urdu, Urdu, English) to a camera rule.

One Kaggle cell: Settings -> Accelerator GPU T4 x2 (or T4), Internet ON. No dataset has to be added.
Paste the whole file in one cell, Save Version -> Save & Run All. The results are saved in /kaggle/working/download/sira_results.zip

Task   : sentence -> rule with 9 slots (event, place, from, to, day, seconds, more_than, except, notify)
Models : 1 keyword rules   2 TF-IDF + linear SVM   3 XLM-R with one output per slot   4 SIRA-mini (our own small network, letters only)
         5 Qwen3-4B without training (0 and 8 examples)   6 Qwen3-0.6B + LoRA   7 Qwen3-4B + LoRA
Tests  : A same phrases as training, new sentences   B new wording (phrases never seen in training)   C free writing (215 sentences written without the generator)
Score  : exact match (all 9 slots right), slot F1, event accuracy, and a simulation: would the camera give the same alerts?
"""
import os, sys, re, json, time, math, gc, zipfile, unicodedata, collections, random, contextlib, base64
import warnings
import numpy as np

warnings.filterwarnings("ignore")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# =====================================================================================
# 0. test C: free writing. 215 sentences written one by one for fixed cards by an AI assistant (not by the generator below, and
#    not collected from real shop owners). They are never used for training. Format: card number | sentence
# =====================================================================================
FREE = """
1 | پارکنگ میں جیسے ہی کسی بندے کی انٹری ہو مجھے واٹس ایپ پہ پیغام آنا چاہیے
2 | yar dukan k andar agar kisi ka panga ho jaye na to mujhe pata lagna chahiye
3 | peer wale din sham 6 baje k baad jo bhi gari lagaye siren baj jana chahiye
4 | if you spot anybody between half past one and 3:30 am ring my phone, the watchman doesn't count
5 | صبح پانچ سے چھ بجے کے دوران کوئی اپنا بیگ بھول کر چلا جائے تو خبر دینا
6 | jab hum dukan band kar k chale jayen aur daftar me 6 se zyada bande nazar ayen to whatsapp pe message karna, guard ko na ginna
7 | yaar aaj barish hogi kya
8 | office me kisi ka bag reh gaya ho to bata dena
9 | شام چار بجے سے لے کر رات کے چار بجے تک آٹھ سے زیادہ لوگ نہیں ہونے چاہئیں، ہو جائیں تو بتانا
10 | subha 5 se din k 3 baje tak daftar me 5 se zyada log na hon, delivery wale ko chor k, warna alert
11 | monday ko godam ki deewar koi tapne ki koshish kare to foran khabar do
12 | can you put on some qawwali for me
13 | جمعرات والے دن گودام میں کوئی دنگا فساد ہو تو مجھے پتہ چل جائے
14 | raat do baje k baad seerhion me koi thela ya bag para mile to batana
15 | raat 11 se subah 4 tak agar koi bhi nazar aye whatsapp kr dena
16 | sham 6 k baad galle wale camere ko koi hath lagaye ya ulta kare to batao
17 | رات ڈھائی بجے کے بعد دروازہ کھلا نظر آئے تو بتانا
18 | let me know when people get into a brawl at the gate
19 | godam me subah 4 se dopahar 12 k beech koi saman chor gaya ho to inform karna
20 | budh ko din 1 baje se raat 2 baje tak store room me koi lawaris bag mile to alert dena
21 | دکان بند ہو اور سیڑھیوں پر کوئی پھسل جائے تو فوراً بتاؤ
22 | office me subah 3 se dopahar 3 bajay tak koi chakkar kha k gir pare to batana
23 | store me aag bharak uthe to usi waqt batana
24 | friday, after half past midnight, if anything is burning out in the street drop me a whatsapp
25 | گودام کا دروازہ بیس منٹ سے زیادہ کھلا پڑا رہے تو یاد دلانا
26 | peer ko sham 6 k baad gate k oopar se koi kood k aye to batao
27 | raat 11 bajy k bad koi camera ka rukh mor de ya us pe kuch daal de to batana
28 | dopahar derh se sarhe 4 k darmyan koi 15 second se zyada aik jagah tika rahe to mujhe phone lagao
29 | رات ساڑھے دس کے بعد گودام میں کوئی گتھم گتھا ہو تو اطلاع دینا
30 | mera electricity ka bill kitna aya hai
31 | kahin bhi mukke chalne lagen to whatsapp pe batana
32 | once we've shut for the day, warn me if over eight people are on the stairs, the guard is fine
33 | دفتر میں میرے ملازموں کے سوا کوئی آئے تو بتانا
34 | raat 8 se 10 tak counter k samne koi gir para to mujhe phone karna
35 | koi grahak counter pe aik ghante se zyada jama rahe to batana, mere larke hon to chalega
36 | shop band ho aur office me koi aadhe minute se zyada ruke to alert
37 | دکان کے اندر دو سے زیادہ لوگ ہوں تو بتاؤ
38 | anybody other than my workers climbing onto the roof, let me know
39 | subah 9 bajne se pehle koi kutta billi nazar aye to bata dena
40 | raat k time godam me koi maar kutai ho rahi ho to batao
41 | رائیڈر کے سوا کوئی بھی آئے تو مجھے بتا دینا
42 | bahar gali me kahin aag lagi dikhe to foran batao
43 | dukan band hai to phir andar koi banda nahi hona chahiye, dikhe to batao
44 | 4 pm to 9 pm: if somebody who isn't staff has been sitting around for over two hours, set off the siren
45 | میرے کزن کامران کو دیکھتے ہی پہچان لینا
46 | dukan me koi 3 mint se zyada phirta rahe to batana, foodpanda wala ho to jane do
47 | seerhion pe kisi ka bag para reh jaye to bta dena
48 | dukan band hone k bad gali me koi gari 2 mint se zyada khari rahe to call karna mujhe
49 | رات کے وقت کوئی بھی نظر آئے تو واٹس ایپ کر دینا
50 | itwar ko agar koi aa jaye to mujhe phone ghuma dena
51 | sham 7 k baad chat pe koi charha hua dikhe matlab koi banda ho wahan to batana
52 | anyone around after 11:30 pm? whatsapp me straight away
53 | صبح ساڑھے پانچ سے شام چھ بجے تک چھت پر بیس سے زیادہ بندے چڑھ جائیں تو بتانا
54 | store room me guard k siwa kisi ka jana mana hai, koi jaye to batao
55 | store wala camera koi chupane ki koshish kare to call kar dena
56 | subah 7 bajne se pehle koi gir para to whatsapp pe khabar karna
57 | رات کو تین سے زیادہ بندے اکٹھے نظر آئیں تو بتاؤ
58 | tell me if a person is on the stairs for longer than ten seconds, skip the guard
59 | dukan band ho jaye uske baad gate pe koi 5 mint se zyada khara ho to batana
60 | sham sarhe saat k bad store me koi 20 minute se zyada guzare to batao
61 | جمعرات کو رات ساڑھے نو کے بعد گیٹ پانچ سیکنڈ سے زیادہ کھلا رہے تو بتانا
62 | jumme ko raat sarhe 9 k baad godaam me 7 se ziada log hon to inform kr dena
63 | shutter down hone k baad andar larai ki awaz nahi balke larai nazar aye to batao
64 | keep an eye out for flames or smoke from 1 in the afternoon till 9 at night and tell me
65 | رات ایک بجے سے دن دو بجے تک گلی والے کیمرے کو کوئی ڈھانپ دے تو سائرن بجنا چاہیے
66 | sham 6 k baad koi bhi gari 10 second se zyada ruke to batana
67 | sham 7 se raat 12 tak gali wali deewar pe koi charhta dikhe to batao
68 | godam ka gate nahi darwaza, wo agar 2 mint se zyada khula ho to whatsapp karna
69 | گیٹ پر جب بھی کوئی آئے مجھے بتا دیا کرو
70 | hafte wale din store room me koi apna bag bhool jaye to batana
71 | seerhion me 3 minute se zyada koi baitha rahe to batao guard k ilawa
72 | tell me when a mob gathers in the street at night
73 | دفتر کا دروازہ کھلا رہ گیا ہو تو سائرن بجا دینا
74 | subah 9 se pehle kahin se bhi dhuan nikle to batana
75 | hafta aur itwar ko raat 2 k baad camera k sath koi cher char kare to batao
76 | raat sarhe 10 k bad sarak pe koi gira hua mile to khabar karna
77 | صبح سات سے ساڑھے تین بجے تک گلی میں کوئی اپنا سامان چھوڑ جائے تو بتانا
78 | weekends before 7 am, if somebody has taken a fall let me know
79 | sham sarhe 6 k baad mere staff k ilawa koi deewar tapay to batao
80 | sham 6 se raat 3 tak koi apna thela wahin chor k nikal jaye to whatsapp kro
81 | میری بیگم کو فون ملا دو
82 | dukan ka shutter 10 mint se zyada khula reh jaye to siren baja dena
83 | din 11 se 1 baje tak koi fazool me khara ho to batana, guard ko chor k
84 | how much did we sell yesterday
85 | رات ڈیڑھ بجے کے بعد گودام میں کوئی گھسے تو بتانا
86 | monday ko raat 8 k baad koi diwar cross kare to whatsapp pe batao
87 | dukan me koi lawaris thela para ho to alarm bajna chahiye
88 | mere customers me se kaun sab se zyada paise wala hai ye batao
89 | رات کو کہیں آگ بھڑک اٹھے تو بتانا
90 | koi 5 second se zyada ruk jaye to batao, bas chowkidar ko chor dena
91 | gate pe raat sarhe 9 k baad 10 se upar log jama hon to batana
92 | friday 3 am to 1 pm, warn me about crowds, guards don't matter
93 | بیس سے زیادہ لوگ اکٹھے ہو جائیں تو مجھے بتانا
94 | raat derh baje k baad store me aag lag gayi to batana foran
95 | raat sarhe 12 k baad store room me koi packet para hua mile jis ka malik na ho to batao
96 | saturday ki raat ko chat se koi gir jaye ya chat pe gira ho to batana
97 | دن بارہ بجے سے رات نو بجے تک آگ یا دھواں دیکھو تو بتا دینا
98 | if people are punching each other on the roof at night I want to know
99 | raat 9 k baad dukan me koi banda dikhai de to batana
100 | subah 3 se 7 baje k beech store me koi chuha billi ya koi janwar nikle to whatsapp karna
101 | رات نو بجے کے بعد گیٹ ایک گھنٹے سے زیادہ کھلا رہے تو بتا دینا
102 | raat 1 baje k baad gate k samne koi 20 second se zyada ruka to siren bajao
103 | office wale camere pe koi tape laga de ya hath rakh de to whatsapp karna
104 | what's the time in Dubai right now
105 | ہفتے اور اتوار کو گودام کی دیوار سے کوئی چڑھ کر آئے تو واٹس ایپ پر بتانا
106 | gate pe aik se zyada bande hon to siren, lekin mere apne worker hon to nahi
107 | jumerat ko koi gir gya to mujhe batana
108 | budh ki raat ko office me koi 2 minute se zyada bethe to batao guard ho to theek hai
109 | رات بارہ بجے کے بعد کوئی بھی گاڑی آ کر کھڑی ہو جائے تو بتانا
110 | subah 7 bajne se pehle godam me staff k siwa koi na aye, aye to batao
111 | mangal ko shop band hone k bad chat pe koi gir jaye to batana
112 | which of these boys is lying to me
113 | گودام میں رات گیارہ کے بعد کوئی ایک گھنٹے سے زیادہ ٹھہرے تو کال کرنا، ڈیلیوری والے کو چھوڑ دینا
114 | raat 12 k baad gali me koi bhi guzre to batana siwaye chowkidar k
115 | din 1 se raat 11 tak dukan ka darwaza khula mile to batana
116 | store room me kisi ne qadam rakha to mujhe batao
117 | چھت پر کوئی پندرہ منٹ سے زیادہ بیٹھا رہے تو سائرن بجا دو
118 | 4 am to 5 pm, somebody not on my staff spending over fifteen seconds in the store room should set off the alarm
119 | hafte ko koi behosh ho k gir jaye to whatsapp karo
120 | cash counter ka camera koi hila de to whatsapp pe batana
121 | شام ساڑھے سات کے بعد کوئی زمین پر گرا نظر آئے تو بتانا
122 | subah 3 se 9 k darmyan chat pe koi charhne lage to phone karna
123 | raat ko store room me koi 15 mint se zyada laga de to batao
124 | let me know about any car standing at the gate
125 | گلی میں کوئی بندہ نظر آئے تو بتاؤ
126 | subah 7 se raat 8 tak gate pe 3 se zyada log na hon guard k ilawa, hon to batao
127 | dukan band karne k baad agar darwaza khula reh gaya ho to siren bajana
128 | 11 baje raat k baad koi bhi banda dikhe batana hai mujhe
129 | گودام میں پانچ سے زیادہ بندے ایک ساتھ ہوں تو بتا دینا
130 | koi camera kharab karne ki koshish kare to whatsapp
131 | sunday subah 10 se pehle godam ki deewar koi phalange to batao
132 | past 10:30 pm there shouldn't be more than twenty people in the office, tell me if there are
133 | پاکستان کا میچ کب ہے
134 | raat ko parking me 6 se zyada larke jama ho jaen to batana
135 | mangal wale din gali me koi jhagra shuru ho to batao
136 | raat sarhe nau k baad godam me kisi ka saman para mile bina bande k to call karo
137 | رات ساڑھے گیارہ سے دن ساڑھے گیارہ تک اسٹور روم میں بارہ سے زیادہ لوگ ہوں تو بتاؤ
138 | midnight to 5 am, if anyone apart from the guard is up on the roof for more than an hour blow the siren
139 | koi aik hi jagah 5 mint se zyada ruka rahe to siren baja dena
140 | daftar me koi gir jaye to batana yar
141 | اتوار کو جب دکان بند ہو سیڑھیوں پر کوئی کتا بلی آئے تو الارم بجا دینا
142 | raat 10:30 k bad godam me koi 5 minute se upar ruke, apna staff na ho, to batao
143 | ye jo larka khara hai is ka naam kya hai
144 | shop's shut and there's a scuffle at the counter? tell me
145 | بدھ کو گارڈ کے سوا گودام میں کوئی جائے تو بتانا
146 | dopahar 2 se raat 9 tak gali me koi 20 sec se zyada khara ho aur mera staff na ho to batana
147 | jumerat ko chat pe koi deewar se charh k aye to batao
148 | chat pe chowkidar k siwa koi gaya to khabar karo
149 | رات ساڑھے دس بجے کے بعد گودام کی دیوار پر گارڈ کے علاوہ کوئی چڑھے تو بتانا
150 | dukan wale camere k aage koi kuch rakh de to batana
151 | gate ka camera koi ghumaye ya dhanpe to batao
152 | from eight in the morning till noon, whatsapp me if the car park has more than 15 people
153 | رات ساڑھے دس کے بعد کوئی آیا تو سائرن بجا دینا
154 | budh ko chat pe larke larne lagen to batana
155 | sham 7 bje k baad godam me guard k ilawa 7 se zyada bande hon to batao
156 | aik waqt me 12 se zyada log nazar aen to batana
157 | پیر کے دن دروازہ کھلا نہیں رہنا چاہیے، رہے تو بتاؤ
158 | warehouse wall, after 7:30 in the evening: if anyone but my staff goes over it, alert me
159 | raat 11 k baad koi kisi se uljhe ya hath uthaye to batana
160 | raat ko parking me kutte ghoom rahe hon to batao
161 | رات بارہ کے بعد کوئی دیوار پھاندے تو بتانا
162 | koi bhi gari derh mint se zyada khari rahe to whatsapp kar dena
163 | gali me koi 1 mint se zyada khara rahe to batana mere mulazim k ilawa
164 | on tuesdays tell me whenever somebody other than an employee walks in
165 | شام ساڑھے سات کے بعد دکان کا شٹر بیس منٹ سے زیادہ کھلا ہو تو بتانا
166 | raat 12 k baad parking me koi 5 mint se zyada ruke to batao, rider ho to khair hai
167 | chat pe koi bandar ya billi waghaira aye to batana
168 | parking me jo gari 5 minute se zyada lagi rahe uska batao
169 | صبح آٹھ بجے سے پہلے اسٹور روم میں کوئی بیگ پڑا ملے تو بتانا
170 | dukan band ho aur andar aag lag jaye to foran batana
171 | raat derh k bad koi bohat der tak mandlata rahe to batao
172 | turn the volume down please
173 | ایک سے زیادہ بندے ہوں تو مجھے بتانا
174 | raat ko daftar me koi billi ghuse to bata dena
175 | din sarhe 12 se raat 12 tak koi janwar dikhe to batana
176 | sham sarhe 6 k baad counter k pas se dhuan uthe to batao
177 | رات کو پارکنگ میں کوئی گاڑی لگا کر جائے تو بتانا
178 | give me a ring if a vehicle pulls up and parks
179 | raat sarhe 9 k baad galle k qareeb aag lage to batana
180 | jumme k din seerhion pe staff k ilawa koi aye to batao
181 | دکان بند ہونے کے بعد سیڑھیوں والا کیمرا کوئی چھپا دے تو بتانا
182 | jumay ko dukan band ho aur seerhion ka camera koi dhanp de to batao
183 | raat barah k baad gate pe koi aye to whatsapp kar dena, chowkidar ka na batana
184 | sundays, if anybody trips and goes down, phone me
185 | صبح ساڑھے سات سے رات ساڑھے آٹھ تک کوئی بکری یا کتا آئے تو بتانا
186 | gali me 15 mint se zyada koi gari lagi rahe to mujhe call karna
187 | dukan band hone k baad seerhion pe koi janwar aa jaye to batana
188 | band hone k baad parking me hatha pai ho to phone karo mujhe
189 | کوئی گاڑی آدھے گھنٹے سے زیادہ کھڑی رہے تو بتا دینا
190 | sham 4 se 7 k darmyan koi kutta waghaira aye to batao
191 | saturday ko sham sarhe 6 k baad guard k ilawa koi chat pe charhe to batana
192 | tell me what that lady is thinking about our prices
193 | رات ساڑھے نو کے بعد گیٹ کے آگے کوئی گاڑی تین منٹ سے زیادہ رکے تو بتاؤ
194 | friday ko din 1 se raat 11 tak camera k samne koi rukawat a jaye to batana
195 | hafte ko sham 4 se raat derh baje tak seerhion pe aag ya dhuan ho to batao
196 | raat 8 se subah 5 tak parking me 10 mint se zyada koi gari khari na ho, ho to batana
197 | دکان کی صفائی کب ہوئی تھی
198 | whatsapp me if some animal has got into the store room
199 | darwaza aadhe ghante se zyada khula rahe to whatsapp pe yaad karwana
200 | dukan band ho to store room me koi bhi jaye mujhe batao
201 | دروازہ تین منٹ سے زیادہ کھلا رہے تو مجھے فون کرنا
202 | seerhion pe barah se zyada log charh jayen to whatsapp karo
203 | raat 9 k baad 4 se zyada bande jama na hon, hon to batana
204 | monday, after 12:30 at night, if a person spends more than three minutes in the shop tell me
205 | رات ساڑھے بارہ کے بعد گودام کا کیمرا کوئی بند یا الٹا کر دے تو بتانا
206 | jumay ko gate pe aag lage to batana
207 | parking me koi gari 20 second se zyada ruki rahe to batao
208 | raat 11 k baad gali me kisi ki larai ho rahi ho to batana
209 | دن ایک بجے سے رات تین بجے تک گلی میں ایک سے زیادہ بندے ہوں تو بتانا
210 | counter pe koi 5 mint se zyada khara rahe aur apna staff na ho to call karo
211 | raat sarhe 10 k baad daftar me aag lage to batana
212 | who was the best employee this month
213 | اسٹور روم میں کوئی گر پڑے تو بتانا
214 | subah 9 bajay se pehle kisi ka chora hua bag nazar aye to batao
215 | raat 1:30 k baad office ka darwaza khula mile to batana
"""

SCRIPT_VERSION = "sira v1.1 (2026-12-26)"
QUICK = os.environ.get("SIRA_QUICK") == "1"                  # quick code test only
FAKE_MODELS = os.environ.get("SIRA_FAKE_MODELS") == "1"      # quick code test with small random models
WORK = os.environ.get("SIRA_WORK", "/kaggle/working")
OUT = os.path.join(WORK, "sira_out")
FIG = os.path.join(OUT, "figures")
DLD = os.path.join(WORK, "download")

N_TRAIN, N_VAL, N_TEST = (400, 60, 60) if QUICK else (8000, 500, 500)
N_MINI = 800 if QUICK else 60000                             # SIRA-mini, second version: more generated sentences
XLMR_ID, XLMR_EPOCHS, XLMR_LR, XLMR_BS = "xlm-roberta-base", (1 if QUICK else 8), 3e-5, 32
MINI_EPOCHS, MINI_LR, MINI_BS = (1 if QUICK else 30), 2e-3, 64
LLM_BIG, LLM_SMALL = "Qwen/Qwen3-4B", "Qwen/Qwen3-0.6B"
LLM_EPOCHS = {LLM_BIG: 1, LLM_SMALL: 3}
LLM_BS, LLM_LR, LLM_MAX_MIN = 8, 2e-4, 70
NBOOT = 200 if QUICK else 2000
T_START = time.time()

print("SCRIPT VERSION:", SCRIPT_VERSION, "| MODE:", "QUICK (test only!)" if QUICK else "FULL", flush=True)


def log(*a):
    print(f"[{(time.time() - T_START) / 60:6.1f} min]", *a, flush=True)


def free(dev):
    gc.collect()
    if dev == "cuda":
        import torch
        torch.cuda.empty_cache()


# =====================================================================================
# 1. the rule: nine slots. A slot that the owner did not mention stays empty (None)
# =====================================================================================
SLOTS = ["event", "place", "from", "to", "day", "seconds", "more_than", "except", "notify"]
EVENTS = ["enter", "loitering", "crowd", "fight", "fall", "fire", "vehicle", "bag_left", "animal", "camera_blocked", "climb", "door_open", "unsupported"]
PLACES = ["gate", "counter", "store_room", "parking", "street", "shop", "roof", "stairs", "office", "warehouse"]
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "weekend"]
SECS = [5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 300, 420, 600, 900, 1200, 1800, 2700, 3600, 7200]
EXC = ["guard", "staff", "rider"]
NOTIFY = ["call", "siren", "whatsapp"]
CLOCK = [f"{h:02d}:{m:02d}" for h in range(24) for m in (0, 30)]
VALUES = {"event": EVENTS, "place": PLACES, "from": CLOCK + ["closed"], "to": CLOCK, "day": DAYS, "seconds": SECS,
          "more_than": list(range(1, 31)), "except": EXC, "notify": NOTIFY}
NEED = {"loitering": "seconds", "crowd": "more_than"}      # without this the rule cannot work: the system asks back
LANGS = ["ro", "ur", "en"]                                  # Roman Urdu, Urdu script, English

# "=" at the end of a phrase: kept out of training, used only in the "new wording" test
L = {}
L["place"] = {
    "gate": dict(ro=["gate pe", "gate par", "gate k paas", "gate ke samne", "main gate pe", "darwaze ke bahar gate pe", "gate k aagay", "gate ke qareeb=", "main gate k pas="],
                 ur=["گیٹ پر", "گیٹ پہ", "گیٹ کے پاس", "گیٹ کے سامنے", "مین گیٹ پر", "گیٹ کے آگے", "گیٹ کے قریب="],
                 en=["at the gate", "near the gate", "at the main gate", "in front of the gate", "by the gate=", "outside the gate"]),
    "counter": dict(ro=["counter pe", "counter par", "counter k paas", "cash counter pe", "galle ke paas", "counter ke peeche", "galle pe", "cash wali jagah pe="],
                    ur=["کاؤنٹر پر", "کاؤنٹر کے پاس", "کیش کاؤنٹر پر", "گلے کے پاس", "کاؤنٹر کے پیچھے", "کاونٹر پہ="],
                    en=["at the counter", "near the counter", "at the cash counter", "behind the counter", "near the cash register", "by the till="]),
    "store_room": dict(ro=["store room men", "store men", "store room ke andar", "store room mein", "store k andar", "stock wale kamre men", "store room me="],
                       ur=["اسٹور روم میں", "سٹور روم میں", "اسٹور میں", "اسٹور کے اندر", "سٹور روم کے اندر=", "سٹاک والے کمرے میں"],
                       en=["in the store room", "inside the storeroom", "in the storage room", "in the stock room", "inside the store room="]),
    "parking": dict(ro=["parking men", "parking mein", "parking area men", "parking ki jagah", "parking wali side pe", "parking k andar="],
                    ur=["پارکنگ میں", "پارکنگ ایریا میں", "پارکنگ کی جگہ", "پارکنگ والی سائیڈ پر="],
                    en=["in the parking", "in the parking lot", "in the parking area", "in the car park="]),
    "street": dict(ro=["gali men", "gali mein", "dukan ke bahar sarak pe", "sarak pe", "bahar gali me", "road pe", "sarak kinare="],
                   ur=["گلی میں", "سڑک پر", "باہر گلی میں", "دکان کے باہر سڑک پر", "روڈ پر="],
                   en=["in the street", "on the street", "on the road", "in the street outside", "on the road outside="]),
    "shop": dict(ro=["dukan men", "dukaan ke andar", "shop men", "dukan k andar", "shop ke andar", "dukaan mein", "dokan me="],
                 ur=["دکان میں", "دکان کے اندر", "شاپ میں", "دوکان میں="],
                 en=["in the shop", "inside the shop", "inside my shop", "in my store", "within the shop="]),
    "roof": dict(ro=["chhat pe", "chat par", "chhat per", "chat pe", "oopar chhat pe="], ur=["چھت پر", "چھت پہ", "اوپر چھت پر="], en=["on the roof", "on the rooftop", "up on the roof="]),
    "stairs": dict(ro=["seerhiyon pe", "seerhion par", "seedhiyon pe", "stairs pe", "seerhiyon ke paas="], ur=["سیڑھیوں پر", "سیڑھیوں کے پاس", "سیڑھیوں پہ="], en=["on the stairs", "near the stairs", "on the staircase="]),
    "office": dict(ro=["office men", "daftar men", "office ke andar", "daftar mein", "office me="], ur=["آفس میں", "دفتر میں", "دفتر کے اندر", "آفس کے اندر="], en=["in the office", "inside the office", "in my office="]),
    "warehouse": dict(ro=["godam men", "godaam mein", "warehouse men", "godam ke andar", "godown men="], ur=["گودام میں", "گودام کے اندر", "ویئر ہاؤس میں="], en=["in the warehouse", "inside the warehouse", "in the godown="]),
}
L["event"] = {
    "enter": dict(ro=["koi aaye", "koi banda aaye", "koi andar aaye", "koi shakhs nazar aaye", "koi dakhil ho", "koi bhi aa jaye", "koi admi dikhe", "koi andar ghuse", "koi insan aaye", "koi banda andar jaye", "koi ghus jaye=", "koi harkat kare koi banda=", "banda nazar aaye="],
                  ur=["کوئی آئے", "کوئی بندہ آئے", "کوئی اندر آئے", "کوئی شخص نظر آئے", "کوئی داخل ہو", "کوئی بھی آ جائے", "کوئی آدمی دکھے", "کوئی گھس جائے=", "کوئی اندر جائے="],
                  en=["someone comes", "anyone enters", "a person enters", "somebody comes in", "a person is seen", "anybody shows up", "someone goes in", "a person walks in=", "there is any person="]),
    "loitering": dict(ro=["koi {D} ruke", "koi banda {D} khara rahe", "koi {D} se zyada khara ho", "koi {D} tak khara rahe", "koi {D} se zyada ruke", "koi {D} wahin ghoomta rahe", "koi shakhs {D} se zyada der rahe", "koi {D} tak wahan se na hile=", "koi banda {D} se upar ruka rahe="],
                      ur=["کوئی {D} رکے", "کوئی بندہ {D} کھڑا رہے", "کوئی {D} سے زیادہ کھڑا ہو", "کوئی {D} تک کھڑا رہے", "کوئی {D} سے زیادہ رکے", "کوئی شخص {D} سے زیادہ دیر رہے", "کوئی {D} تک وہاں گھومتا رہے="],
                      en=["someone stays for {D}", "anyone stands for more than {D}", "a person waits longer than {D}", "somebody hangs around for {D}", "a person stands there for {D}", "someone loiters for {D}", "anyone lingers more than {D}="]),
    "loitering0": dict(ro=["koi zyada der khara rahe", "koi kafi der ruke", "koi bila wajah khara rahe", "koi faltu khara ho", "koi der tak ghoomta rahe=", "koi ruk jaye"],
                       ur=["کوئی زیادہ دیر کھڑا رہے", "کوئی کافی دیر رکے", "کوئی بلا وجہ کھڑا رہے", "کوئی دیر تک گھومتا رہے="],
                       en=["someone stands for too long", "anyone is loitering", "a person hangs around", "someone stays too long", "somebody keeps standing there="]),
    "crowd": dict(ro=["{N} log jama hon", "{N} bande hon", "{N} log ho jayen", "{N} log khare hon", "{N} log aa jayen", "{N} afrad ikathe hon", "{N} customer ho jayen", "{N} bandon ka rush ho="],
                  ur=["{N} لوگ جمع ہوں", "{N} بندے ہوں", "{N} لوگ ہو جائیں", "{N} افراد اکٹھے ہوں", "{N} لوگ آ جائیں", "{N} گاہک ہو جائیں="],
                  en=["there are {N} people", "{N} people gather", "{N} persons are standing", "{N} people come together", "{N} customers are there", "a group of {N} people forms="]),
    "crowd0": dict(ro=["rush ho jaye", "bheer ho jaye", "bohat log jama ho jayen", "zyada log ikathe hon", "bheer lag jaye="], ur=["رش ہو جائے", "بھیڑ ہو جائے", "بہت لوگ جمع ہو جائیں", "بھیڑ لگ جائے="],
                   en=["it gets crowded", "there is a crowd", "too many people gather", "a crowd forms="]),
    "fight": dict(ro=["larai ho", "koi larai kare", "jhagra ho", "log aapas men laren", "maar peet ho", "larai jhagra ho jaye", "koi kisi ko maare", "hatha pai ho=", "larai shuru ho jaye"],
                  ur=["لڑائی ہو", "جھگڑا ہو", "کوئی لڑائی کرے", "مار پیٹ ہو", "لڑائی جھگڑا ہو جائے", "کوئی کسی کو مارے", "ہاتھا پائی ہو="],
                  en=["there is a fight", "people start fighting", "someone hits another person", "a fight breaks out", "two people are fighting", "anyone gets violent=", "somebody punches someone"]),
    "fall": dict(ro=["koi gir jaye", "koi banda gire", "koi zameen pe gir jaye", "koi behosh ho kar gire", "koi phisal kar gir jaye", "koi neeche gira para ho="], ur=["کوئی گر جائے", "کوئی بندہ گرے", "کوئی زمین پر گر جائے", "کوئی پھسل کر گر جائے", "کوئی نیچے گرا پڑا ہو="],
                 en=["someone falls", "a person falls down", "anyone collapses", "somebody slips and falls", "a person is lying on the floor="]),
    "fire": dict(ro=["aag lage", "aag lag jaye", "dhuan nazar aaye", "dhuan ya aag ho", "aag ya dhuwan dikhe", "kahin dhuan uthe=", "shola nazar aaye"], ur=["آگ لگے", "آگ لگ جائے", "دھواں نظر آئے", "آگ یا دھواں ہو", "کہیں دھواں اٹھے="],
                 en=["there is fire", "a fire starts", "there is smoke", "you see smoke or fire", "something catches fire", "smoke comes out="]),
    "vehicle": dict(ro=["koi gari khari ho", "koi gaari park kare", "koi bike khari kare", "koi gari khari kar de", "koi motorcycle khari ho", "koi rickshaw khara ho", "gari rasta rok kar khari ho=", "koi apni car laga de="],
                    ur=["کوئی گاڑی کھڑی ہو", "کوئی گاڑی پارک کرے", "کوئی بائیک کھڑی کرے", "کوئی موٹر سائیکل کھڑی ہو", "کوئی رکشہ کھڑا ہو", "کوئی اپنی گاڑی لگا دے="],
                    en=["a car is parked", "someone parks a car", "a vehicle stops", "a motorbike is parked", "any vehicle is standing", "a car blocks the way="]),
    "vehicleD": dict(ro=["koi gari {D} khari rahe", "koi gaari {D} se zyada khari ho", "koi bike {D} tak khari rahe", "gari {D} se upar park rahe="], ur=["کوئی گاڑی {D} کھڑی رہے", "کوئی گاڑی {D} سے زیادہ کھڑی ہو", "کوئی بائیک {D} تک کھڑی رہے="],
                     en=["a car stays parked for {D}", "a vehicle stands for more than {D}", "a bike is parked longer than {D}="]),
    "bag_left": dict(ro=["koi bag chhor jaye", "koi lawaris bag para ho", "koi apna saman chhor kar chala jaye", "koi thaila rakh kar chala jaye", "lawaris saman para ho", "koi packet phenk kar chala jaye="],
                     ur=["کوئی بیگ چھوڑ جائے", "کوئی لاوارث بیگ پڑا ہو", "کوئی اپنا سامان چھوڑ کر چلا جائے", "لاوارث سامان پڑا ہو", "کوئی تھیلا رکھ کر چلا جائے="],
                     en=["someone leaves a bag", "a bag is left alone", "there is an unattended bag", "someone leaves their luggage", "a bag is lying there with nobody=", "anyone forgets a bag"]),
    "animal": dict(ro=["koi kutta aaye", "billi andar aa jaye", "koi janwar aaye", "kutta ya billi nazar aaye", "koi janwar ghus aaye", "gaye ya bakri aa jaye=", "kutta ghoom raha ho"], ur=["کوئی کتا آئے", "بلی اندر آ جائے", "کوئی جانور آئے", "کتا یا بلی نظر آئے", "کوئی جانور گھس آئے="],
                   en=["a dog comes", "a cat gets in", "any animal enters", "there is a dog or a cat", "a stray animal comes in="]),
    "camera_blocked": dict(ro=["koi camera dhak de", "camera pe kapra dal de", "koi camera ghuma de", "camera band ho jaye", "koi camera ko chhere", "camera ke aage koi haath rakhe=", "koi camera tor de"],
                           ur=["کوئی کیمرا ڈھک دے", "کیمرے پر کپڑا ڈال دے", "کوئی کیمرا گھما دے", "کوئی کیمرے کو چھیڑے", "کیمرا بند ہو جائے="],
                           en=["someone covers the camera", "the camera is blocked", "anyone moves the camera", "somebody touches the camera", "the camera view gets hidden="]),
    "climb": dict(ro=["koi deewar phalange", "koi deewar pe charhe", "koi diwar kood kar aaye", "koi gate phalang kar aaye", "koi oopar charhe", "koi deewar tap kar andar aaye="], ur=["کوئی دیوار پھلانگے", "کوئی دیوار پر چڑھے", "کوئی دیوار کود کر آئے", "کوئی اوپر چڑھے", "کوئی دیوار ٹاپ کر اندر آئے="],
                  en=["someone climbs the wall", "anyone jumps over the wall", "a person climbs over", "somebody climbs the fence", "someone scales the wall="]),
    "door_open": dict(ro=["darwaza khula rahe", "darwaza khula reh jaye", "shutter khula ho", "darwaza khula chhor de koi", "koi door band na kare=", "door open reh jaye"], ur=["دروازہ کھلا رہے", "دروازہ کھلا رہ جائے", "شٹر کھلا ہو", "کوئی دروازہ کھلا چھوڑ دے="],
                      en=["the door is left open", "the door stays open", "the shutter is open", "someone leaves the door open", "nobody closes the door="]),
    "door_openD": dict(ro=["darwaza {D} khula rahe", "darwaza {D} se zyada khula rahe", "shutter {D} tak khula reh jaye="], ur=["دروازہ {D} کھلا رہے", "دروازہ {D} سے زیادہ کھلا رہے", "شٹر {D} تک کھلا رہ جائے="],
                       en=["the door stays open for {D}", "the door is open for more than {D}", "the shutter is left open for {D}="]),
}
# "more than N" and "N or more" are different numbers: "5 ya zyada" means more than 4
L["n_more"] = dict(ro=["{n} se zyada", "{n} se zyda", "{n} se ziada", "{n} se upar"], ur=["{n} سے زیادہ", "{n} سے زائد", "{n} سے اوپر"], en=["more than {n}", "over {n}", "above {n}"])
L["n_least"] = dict(ro=["{n} ya zyada", "{n} ya is se zyada", "kam az kam {n}"], ur=["{n} یا زیادہ", "{n} یا اس سے زیادہ", "کم از کم {n}"], en=["{n} or more", "at least {n}"])
L["except"] = {
    "guard": dict(ro=["guard ho to rehne do", "guard ko chhor kar", "guard ke ilawa", "guard ho to ignore karo", "guard ho to alert mat karna", "chowkidar ho to koi baat nahi", "siwaye guard ke", "guard ho to chhor dena=", "chowkidar k ilawa"],
                  ur=["گارڈ ہو تو رہنے دو", "گارڈ کے علاوہ", "گارڈ کو چھوڑ کر", "گارڈ ہو تو الرٹ مت کرنا", "چوکیدار ہو تو کوئی بات نہیں", "سوائے گارڈ کے="],
                  en=["except the guard", "ignore the guard", "but not for the guard", "unless it is the guard", "not if it is the security guard=", "leave the watchman out"]),
    "staff": dict(ro=["staff ho to rehne do", "staff ke ilawa", "mere mulazim hon to koi baat nahi", "staff ko chhor kar", "worker ho to ignore karo", "mulazim ho to alert mat karna", "apne staff wale hon to chhor do="],
                  ur=["اسٹاف کے علاوہ", "اسٹاف ہو تو رہنے دو", "ملازم ہو تو الرٹ مت کرنا", "ملازموں کو چھوڑ کر", "میرے ورکر ہوں تو کوئی بات نہیں="],
                  en=["except my staff", "ignore the staff", "unless it is an employee", "but not for workers", "not if it is one of my employees="]),
    "rider": dict(ro=["delivery wala ho to rehne do", "rider ke ilawa", "foodpanda wala ho to ignore karo", "delivery boy ko chhor kar", "rider ho to koi masla nahi="], ur=["ڈیلیوری والا ہو تو رہنے دو", "رائیڈر کے علاوہ", "ڈیلیوری بوائے کو چھوڑ کر", "رائیڈر ہو تو کوئی مسئلہ نہیں="],
                  en=["except the delivery rider", "ignore delivery boys", "unless it is a rider", "but not for the delivery guy="]),
}
L["notify"] = {
    None: dict(ro=["to mujhe batao", "to alert karo", "to mujhe bata dena", "to alert bhej do", "to khabar karo", "to foran batana", "to notification do", "to mujhe inform karo", "mujhe pata chalna chahiye=", "to mujhe agah karna="],
               ur=["تو مجھے بتاؤ", "تو الرٹ کرو", "تو مجھے بتا دینا", "تو الرٹ بھیج دو", "تو خبر کرو", "تو فوراً بتانا", "تو مجھے اطلاع دو", "تو مجھے آگاہ کرنا="],
               en=["tell me", "alert me", "let me know", "send me an alert", "notify me", "inform me", "give me a heads up="]),
    "call": dict(ro=["to mujhe call karo", "to phone karna", "to call kar dena", "to foran call karo", "to mujhe phone kar ke batao", "to ghanti maar dena mobile pe="], ur=["تو مجھے کال کرو", "تو فون کرنا", "تو کال کر دینا", "تو فوراً فون کر کے بتاؤ="], en=["call me", "phone me", "give me a call", "ring me up="]),
    "siren": dict(ro=["to siren baja do", "to alarm bajao", "to siren chala dena", "to zor se alarm baje", "to hooter baja dena="], ur=["تو سائرن بجا دو", "تو الارم بجاؤ", "تو سائرن چلا دینا", "تو زور سے الارم بجے="], en=["sound the siren", "play the alarm", "ring the alarm", "turn on the siren="]),
    "whatsapp": dict(ro=["to whatsapp karo", "to mujhe whatsapp pe batao", "to whatsapp pe message kar do", "to WhatsApp kar dena", "to watsapp pe bhej dena="], ur=["تو واٹس ایپ کرو", "تو مجھے واٹس ایپ پر بتاؤ", "تو واٹس ایپ پر میسج کر دو", "تو واٹس ایپ کر دینا="], en=["message me on WhatsApp", "send me a whatsapp", "whatsapp me", "text me on whatsapp="]),
}
L["day"] = {
    "monday": dict(ro=["monday ko", "peer ko", "peer ke din", "somwar ko="], ur=["پیر کو", "پیر کے دن", "سوموار کو="], en=["on monday", "on mondays"]),
    "tuesday": dict(ro=["tuesday ko", "mangal ko", "mangal ke din"], ur=["منگل کو", "منگل کے دن"], en=["on tuesday", "on tuesdays"]),
    "wednesday": dict(ro=["wednesday ko", "budh ko", "budh ke din"], ur=["بدھ کو", "بدھ کے دن"], en=["on wednesday", "on wednesdays"]),
    "thursday": dict(ro=["thursday ko", "jumeraat ko", "jumerat ke din", "jumay raat ko="], ur=["جمعرات کو", "جمعرات کے دن"], en=["on thursday", "on thursdays"]),
    "friday": dict(ro=["friday ko", "jumma ko", "jumay ke din", "juma ko", "jummay ko="], ur=["جمعہ کو", "جمعے کے دن", "جمعہ کے دن"], en=["on friday", "on fridays"]),
    "saturday": dict(ro=["saturday ko", "hafte ke din", "hafta ko", "sanichar ko="], ur=["ہفتے کے دن", "ہفتہ کو", "ہفتے کو"], en=["on saturday", "on saturdays"]),
    "sunday": dict(ro=["sunday ko", "itwar ko", "itwaar ke din", "sirf sunday ko", "etwar ko="], ur=["اتوار کو", "اتوار کے دن", "صرف اتوار کو="], en=["on sunday", "on sundays", "only on sunday="]),
    "weekend": dict(ro=["weekend pe", "weekend ko", "hafta itwar ko", "saturday sunday ko="], ur=["ویک اینڈ پر", "ہفتہ اتوار کو", "ہفتہ اور اتوار کو="], en=["on weekends", "on the weekend", "on saturday and sunday="]),
}
L["everyday"] = dict(ro=["roz", "har roz", "rozana"], ur=["روز", "ہر روز", "روزانہ"], en=["every day", "daily"])
L["night"] = dict(ro=["raat ko", "raat men", "raat ke waqt", "raat k time"], ur=["رات کو", "رات میں", "رات کے وقت"], en=["at night", "during the night", "in the night"])
L["closed"] = dict(ro=["dukan band hone ke baad", "jab dukaan band ho", "dukan band ho to", "closing ke baad", "band hone k baad", "jab shop close ho=", "shutter girne ke baad="], ur=["دکان بند ہونے کے بعد", "جب دکان بند ہو", "بند ہونے کے بعد", "کلوزنگ کے بعد="],
                   en=["after closing", "when the shop is closed", "after the shop closes", "once we are closed=", "outside opening hours"])
L["after"] = dict(ro=["{a} ke baad", "{a} k baad", "{a} ke bad"], ur=["{a} کے بعد"], en=["after {a}", "past {a}"])
L["before"] = dict(ro=["{a} se pehle", "{a} se pehlay"], ur=["{a} سے پہلے"], en=["before {a}"])
L["range"] = dict(ro=["{a} se {b} tak", "{a} se le kar {b} tak", "{a} se {b} ke darmiyan", "{a} aur {b} ke beech="], ur=["{a} سے {b} تک", "{a} سے لے کر {b} تک", "{a} اور {b} کے درمیان="], en=["from {a} to {b}", "between {a} and {b}", "{a} to {b}", "from {a} until {b}="])
UNSUP = dict(
    ro=["{P} aaye to us ko chehre se pehchan kar batao", "jab {P} aaye to us ka naam batao", "{P} ka chehra yaad rakho aur aane pe batao", "logon ki baatein record karo", "customer kya baat kar rahe hain wo sunao", "awaz record kar ke bhejo", "jo banda chor lagta ho us ka batao",
        "shakal se jo shareef na lage us pe alert do", "aaj mausam kaisa hai", "light band kar do", "mujhe aaj ki sale batao", "darwaza lock kar do", "gana chala do", "camera ki recording delete kar do", "{P} ko message bhejo ke dukan pe aa jaye", "aaj kitna paisa aaya",
        "kis ka mood kharab hai ye batao", "customer ghusse men hai ya khush ye batao", "{P} kahan gaya hai", "mujhe khabrein sunao", "AC on kar do", "banday ka CNIC number nikalo", "jo bhi aaye us ka naam likh lo", "logon ki umar batao", "pankha chala do dukan ka=", "{P} ki shakal pehchano=",
        "do bande kya baat kar rahe hain wo likh do=", "aaj match kaun jeeta=", "mera bill jama kara do", "stock khatam ho to order kar do="],
    ur=["{P} آئے تو چہرے سے پہچان کر بتاؤ", "جب {P} آئے تو اس کا نام بتاؤ", "لوگوں کی باتیں ریکارڈ کرو", "آواز ریکارڈ کر کے بھیجو", "جو بندہ چور لگتا ہو اس کا بتاؤ", "آج موسم کیسا ہے", "لائٹ بند کر دو", "مجھے آج کی سیل بتاؤ", "دروازہ لاک کر دو", "گانا چلا دو", "کیمرے کی ریکارڈنگ ڈیلیٹ کر دو",
        "گاہک غصے میں ہے یا خوش یہ بتاؤ", "{P} کہاں گیا ہے", "اے سی آن کر دو", "جو بھی آئے اس کا نام لکھ لو", "لوگوں کی عمر بتاؤ", "{P} کی شکل پہچانو=", "پنکھا چلا دو=", "آج کتنا پیسہ آیا="],
    en=["recognise {P} by face and tell me", "tell me the name of everyone who comes in", "record what people are saying", "listen to the customers and write it down", "tell me who looks like a thief", "what is the weather today", "turn off the lights", "show me today's sales",
        "lock the door", "play some music", "delete the recording", "tell me if the customer is angry or happy", "where did {P} go", "switch on the AC", "find the CNIC number of this man", "tell me how old people are", "remember the face of {P}=", "send {P} a message to come to the shop", "who won the match today=", "order more stock="])
NAMED = dict(ro=["{tm} {P} {pl} aaye {nt}", "jab {P} {pl} nazar aaye {nt}", "agar {P} {tm} {pl} aaye {nt}", "{P} {pl} dikhe {nt}="], ur=["{tm} {P} {pl} آئے {nt}", "جب {P} {pl} نظر آئے {nt}", "اگر {P} {pl} دکھے {nt}="],
             en=["{nt} if {P} comes {pl} {tm}", "when {P} arrives {pl}, {nt}", "{tm} {nt} if you see {P} {pl}", "{nt} as soon as {P} is {pl}="])
PEOPLE = dict(ro=["Ahmed", "Ali", "mera bhai", "Bilal", "mera partner", "Usman", "Sana", "pichla wala chor"], ur=["احمد", "علی", "میرا بھائی", "بلال", "عثمان", "ثنا"], en=["Ahmed", "Ali", "my brother", "Bilal", "Usman", "Sana"])

NUM = dict(
    ro={1: ["aik", "ek"], 2: ["do"], 3: ["teen", "tin"], 4: ["char", "chaar"], 5: ["paanch", "panch"], 6: ["chhe", "chay"], 7: ["saat", "sat"], 8: ["aath", "ath"], 9: ["nau", "no"], 10: ["das", "dus"], 11: ["gyarah", "giyara"], 12: ["barah", "bara"], 15: ["pandrah", "pandra"], 20: ["bees", "bis"], 30: ["tees", "tis"]},
    ur={1: ["ایک"], 2: ["دو"], 3: ["تین"], 4: ["چار"], 5: ["پانچ"], 6: ["چھ"], 7: ["سات"], 8: ["آٹھ"], 9: ["نو"], 10: ["دس"], 11: ["گیارہ"], 12: ["بارہ"], 15: ["پندرہ"], 20: ["بیس"], 30: ["تیس"]},
    en={1: ["one"], 2: ["two"], 3: ["three"], 4: ["four"], 5: ["five"], 6: ["six"], 7: ["seven"], 8: ["eight"], 9: ["nine"], 10: ["ten"], 11: ["eleven"], 12: ["twelve"], 15: ["fifteen"], 20: ["twenty"], 30: ["thirty"]})
PART = dict(ro=dict(m=["subah", "subha", "fajar ke waqt subah"][:2], n=["dopahar", "dopehar"], e=["sham", "shaam"], r=["raat", "rat"]), ur=dict(m=["صبح"], n=["دوپہر"], e=["شام"], r=["رات"]))
UR_DIG = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


def pick(rs, lst, held=False):
    """held=False: training phrases only. held=True: a phrase that never appears in training, if there is one."""
    a = [x for x in lst if x.endswith("=")] if held else [x for x in lst if not x.endswith("=")]
    a = a or lst
    return a[rs.randint(len(a))].rstrip("=")


def num(rs, n, lg):
    if n in NUM[lg] and rs.rand() < 0.4:
        w = NUM[lg][n]
        return w[rs.randint(len(w))]
    return str(n).translate(UR_DIG) if lg == "ur" and rs.rand() < 0.35 else str(n)


def say_clock(rs, t, lg, short=False):
    h, m = int(t[:2]), int(t[3:])
    if lg == "en":
        h12, ap = (h % 12) or 12, "am" if h < 12 else "pm"
        k = rs.randint(6)
        if k == 0:
            return t
        c = f"{h12}:{m:02d}" if m else (str(h12) if k != 1 else f"{h12}:00")
        if k == 2 and not m:
            p = "in the morning" if 4 <= h < 12 else "in the afternoon" if 12 <= h < 17 else "in the evening" if 17 <= h < 20 else "at night"
            return f"{h12} {p}"
        return c + rs.choice([" " + ap, ap, " " + ap.upper()])
    p = "m" if 4 <= h < 12 else "n" if 12 <= h < 16 else "e" if 16 <= h < 20 else "r"
    P = PART[lg][p]; P = P[rs.randint(len(P))]
    h12 = (h % 12) or 12
    if m and rs.rand() < 0.65 and h12 not in (1, 2):
        c = rs.choice(["saarhe ", "sarhay ", "sade "] if lg == "ro" else ["ساڑھے "]) + num(rs, h12, lg)
    elif m and h12 in (1, 2) and rs.rand() < 0.6:
        c = {("ro", 1): "derh", ("ro", 2): "dhai", ("ur", 1): "ڈیڑھ", ("ur", 2): "ڈھائی"}[(lg, h12)]
    elif m:
        c = f"{h12}:30" if lg == "ro" or rs.rand() < 0.6 else f"{h12}:30".translate(UR_DIG)
    else:
        c = num(rs, h12, lg)
    b = rs.choice(["baje", "bajay", "bje"] if lg == "ro" else ["بجے"])
    k = rs.randint(5)
    if short:
        return f"{P} {c}"
    return f"{P} {c} {b}" if k < 3 else f"{c} {b} {P}" if k == 3 else f"{P} {'ke' if lg == 'ro' else 'کے'} {c} {b}"


def say_secs(rs, s, lg):
    W = dict(ro=(["second", "sec", "seconds"], ["minute", "mint", "min"], ["ghanta", "ghantay"]), ur=(["سیکنڈ"], ["منٹ"], ["گھنٹہ", "گھنٹے"]), en=(["seconds", "sec", "secs"], ["minutes", "min", "mins"], ["hour", "hours"]))[lg]
    p = lambda i: W[i][rs.randint(len(W[i]))]
    sp = {("ro", 30): "aadha minute", ("ro", 90): "derh minute", ("ro", 1800): "aadha ghanta", ("ur", 30): "آدھا منٹ", ("ur", 90): "ڈیڑھ منٹ", ("ur", 1800): "آدھا گھنٹہ",
          ("en", 30): "half a minute", ("en", 90): "one and a half minutes", ("en", 1800): "half an hour", ("ro", 2700): "paun ghanta", ("ur", 2700): "پون گھنٹہ"}
    if (lg, s) in sp and (s == 90 or rs.rand() < 0.4):
        return sp[(lg, s)]
    if s % 3600 == 0:
        n = s // 3600
        return f"{num(rs, n, lg)} {W[2][0] if n == 1 else W[2][1]}"
    if s >= 60 and s % 60 == 0 and not (s in (60, 120) and rs.rand() < 0.15):
        n = s // 60
        if lg == "en" and n == 1:
            return str(rs.choice(["1 minute", "one minute", "a minute"]))
        return f"{num(rs, n, lg)} {p(1)}"
    return f"{num(rs, s, lg)} {p(0)}"


RO_SP = [(r"\bke\b", "k"), (r"\bmen\b", "mein"), (r"\bmen\b", "me"), (r"\bmein\b", "main"), (r"\bpe\b", "par"), (r"\bpe\b", "py"), (r"\bto\b", "tou"), (r"\bkoi\b", "koe"), (r"\bzyada\b", "ziyada"), (r"\bzyada\b", "zada"), (r"\bmujhe\b", "mjhe"), (r"\bmujhe\b", "muje"),
         (r"\bbatao\b", "btao"), (r"\bkaro\b", "kro"), (r"\braat\b", "rat"), (r"\bho\b", "hoo"), (r"\baaye\b", "aye"), (r"\baaye\b", "ae"), (r"\bkhara\b", "khada"), (r"\brahe\b", "rhe"), (r"\bjaye\b", "jae"), (r"\bdukan\b", "dukaan"), (r"\bdarwaza\b", "darwaaza"),
         (r"\bsecond\b", "sekand"), (r"\bbaad\b", "bad"), (r"\bilawa\b", "elawa"), (r"\bkar\b", "kr"), (r"\bbanda\b", "bnda"), (r"\bstore\b", "istor"), (r"\bbaje\b", "bjy")]


def noise(rs, s, lg):
    if lg == "ro":
        for a, b in RO_SP:
            if rs.rand() < 0.10:
                s = re.sub(a, b, s)
    if lg == "ur":
        if rs.rand() < 0.15:
            s = s.replace("ؤ", "و").replace("ئ", "ی")
        if rs.rand() < 0.1:
            s = s.replace("ں", "ن")
    if lg != "ur" and rs.rand() < 0.15:
        w = s.split(); i = rs.randint(len(w))
        if len(w[i]) > 4 and w[i].isalpha():
            j = rs.randint(1, len(w[i]) - 1)
            w[i] = w[i][:j] + (w[i][j + 1:] if rs.rand() < 0.6 else w[i][j] + w[i][j:])
            s = " ".join(w)
    r = rs.rand()
    if lg != "ur":
        s = s[0].upper() + s[1:] if r < 0.3 else s.upper() if r > 0.985 else s
    if rs.rand() < 0.2:
        s += "۔" if lg == "ur" else "."
    return re.sub(r"\s+", " ", s).strip()


# how often each event may carry a place / which places make sense
EV_W = dict(enter=5, loitering=5, crowd=3.5, fight=2, fall=1.5, fire=1.5, vehicle=2.5, bag_left=1.5, animal=1.5, camera_blocked=1.5, climb=1.5, door_open=2, unsupported=3)
EV_PLACE = {"vehicle": ["gate", "parking", "street"], "climb": ["gate", "roof", "warehouse", "street"], "door_open": ["shop", "store_room", "office", "warehouse", "gate"]}


def sample_rule(rs):
    """A random rule that makes sense. The sentence is written from it afterwards, so the right answer is always known."""
    ev = str(rs.choice(list(EV_W), p=np.array(list(EV_W.values())) / sum(EV_W.values())))
    r = dict.fromkeys(SLOTS); r["event"] = ev
    if ev == "unsupported":
        return r
    if rs.rand() < 0.68:
        P = EV_PLACE.get(ev, PLACES); r["place"] = str(P[rs.randint(len(P))])
    k = rs.rand()
    if k < 0.24:
        r["from"], r["to"] = str(rs.choice([c for c in CLOCK if c >= "18:00" or c <= "02:00"], p=None)), "06:00"          # after X
    elif k < 0.29:
        r["from"], r["to"] = "00:00", str(rs.choice(["05:00", "06:00", "06:30", "07:00", "08:00", "09:00", "10:00"]))        # before X
    elif k < 0.47:
        a = rs.randint(48); r["from"], r["to"] = CLOCK[a], CLOCK[(a + rs.randint(2, 28)) % 48]
        if rs.rand() < 0.6:
            r["from"], r["to"] = r["from"][:2] + ":00", r["to"][:2] + ":00"
        if r["from"] == r["to"]:
            r["to"] = CLOCK[(CLOCK.index(r["from"]) + 6) % 48]
    elif k < 0.54:
        r["from"], r["to"] = "22:00", "06:00"                                                                                    # at night
    elif k < 0.62:
        r["from"] = "closed"
    if rs.rand() < 0.16:
        r["day"] = str(rs.choice(DAYS))
    if ev == "loitering" and rs.rand() < 0.88 or ev in ("vehicle", "door_open") and rs.rand() < 0.5:
        r["seconds"] = int(rs.choice(SECS))
    if ev == "crowd" and rs.rand() < 0.88:
        r["more_than"] = int(rs.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30]))
    if ev in ("enter", "loitering", "crowd", "climb") and rs.rand() < 0.38:
        r["except"] = str(rs.choice(EXC, p=[0.5, 0.35, 0.15]))
    if rs.rand() < 0.28:
        r["notify"] = str(rs.choice(NOTIFY))
    return r


def say_time(rs, r, lg, held):
    f, t = r["from"], r["to"]
    if f is None:
        return ""
    if f == "closed":
        return pick(rs, L["closed"][lg], held)
    if (f, t) == ("22:00", "06:00") and rs.rand() < 0.6:
        return pick(rs, L["night"][lg])
    if t == "06:00" and (f >= "18:00" or f <= "02:00") and rs.rand() < 0.85:
        return pick(rs, L["after"][lg]).format(a=say_clock(rs, f, lg))
    if f == "00:00" and "05:00" <= t <= "10:00":
        return pick(rs, L["before"][lg]).format(a=say_clock(rs, t, lg))
    sh = lg != "en" and rs.rand() < 0.3
    return pick(rs, L["range"][lg], held).format(a=say_clock(rs, f, lg, sh), b=say_clock(rs, t, lg))


def say(rs, r, lg, held=False):
    """Write one sentence for a rule. held=True: the event phrase, and often others, never appear in training."""
    H = lambda: held and rs.rand() < 0.5
    if r["event"] == "unsupported":
        P = PEOPLE[lg][rs.randint(len(PEOPLE[lg]))]
        if rs.rand() < 0.4:                                  # a named person: that needs face recognition, which the system does not do
            pl = pick(rs, L["place"][PLACES[rs.randint(len(PLACES))]][lg]) if rs.rand() < 0.6 else ""
            tm = say_time(rs, dict(r, **{"from": str(rs.choice(CLOCK[36:])), "to": "06:00"}), lg, False) if rs.rand() < 0.4 else ""
            nt = pick(rs, L["notify"][None][lg])
            t = pick(rs, NAMED[lg], held).format(P=P, pl=pl, tm=tm, nt=nt)
        else:
            t = pick(rs, UNSUP[lg], held).format(P=P)
        return noise(rs, re.sub(r"\s+", " ", t).strip(), lg)
    mix = lg == "ro" and rs.rand() < 0.10                   # some Roman Urdu speakers use the English place or time
    ev, key = r["event"], r["event"]
    if ev in ("loitering", "crowd") and r[NEED[ev]] is None:
        key += "0"
    if ev in ("vehicle", "door_open") and r["seconds"]:
        key += "D"
    e = pick(rs, L["event"][key][lg], held)
    if "{D}" in e:
        e = e.replace("{D}", say_secs(rs, r["seconds"], lg))
    if "{N}" in e:
        n = r["more_than"]
        e = e.replace("{N}", pick(rs, L["n_more"][lg]).format(n=num(rs, n, lg)) if rs.rand() < 0.65 else pick(rs, L["n_least"][lg]).format(n=num(rs, n + 1, lg)))
    pl = pick(rs, L["place"][r["place"]]["en" if mix and rs.rand() < 0.3 else lg], H()) if r["place"] else ""
    tm = say_time(rs, r, lg, H())
    dy = pick(rs, L["day"][r["day"]][lg], H()) if r["day"] else (pick(rs, L["everyday"][lg]) if rs.rand() < 0.05 else "")
    nt = pick(rs, L["notify"][r["notify"]][lg], H())
    ex = pick(rs, L["except"][r["except"]][lg], H()) if r["except"] else ""
    if lg == "en":
        core = f"{e} {pl}".strip(); k = rs.randint(5)
        s = {0: f"{nt} if {core} {tm} {dy}", 1: f"if {core} {tm} {dy}, {nt}", 2: f"{tm} {dy} if {core} {nt}", 3: f"{dy} {tm}, {nt} when {core}", 4: f"{nt} when {core} {dy} {tm}"}[k]
        if ex:
            s = f"{s}, {ex}" if rs.rand() < 0.85 or k not in (1, 2) else s.replace(nt, f"{nt} {ex}")
        s = re.sub(r"\s+,", ",", re.sub(r"\s+", " ", s)).strip(" ,")
        if rs.rand() < 0.12:
            s = "please " + s
        return noise(rs, s, lg)
    agar, comma = dict(ro=("agar", ","), ur=("اگر", "،"))[lg]
    parts = [x for x in ([tm, dy, pl], [dy, tm, pl], [pl, tm, dy], [tm, pl, dy])[rs.choice(4, p=[0.45, 0.2, 0.25, 0.1])] if x]
    k = rs.rand(); bare = re.sub(r"^(to|تو) ", "", nt)
    if ex and rs.rand() < 0.3 and not re.search(r"\b(ho|hon) to\b|ہو تو|ہوں تو", ex):     # "guard ke ilawa koi aaye"
        e, ex = f"{ex} {e}", ""
    if k < 0.45:
        s = " ".join(parts + [e, nt])
    elif k < 0.7:
        i = rs.randint(len(parts) + 1); s = " ".join(parts[:i] + [agar] + parts[i:] + [e, nt])
    elif k < 0.85:
        s = f"{bare} {agar} " + " ".join(parts + [e])
    else:
        s = " ".join([agar, e.replace("koi ", "koi " + (pl + " " if pl else ""), 1) if lg == "ro" and "koi " in e else f"{pl} {e}"] + [x for x in (tm, dy) if x]) + f" {nt}"
    if ex:
        s += rs.choice([f"{comma} {ex}", f" {ex}", f" {'lekin' if lg == 'ro' else 'لیکن'} {ex}"])
    if rs.rand() < 0.06:
        s = ("bhai " if lg == "ro" else "بھائی ") + s
    return noise(rs, s, lg)


def make_set(n, seed, held=False, avoid=()):
    rs, out, seen = np.random.RandomState(seed), [], set(avoid)
    while len(out) < n:
        r = sample_rule(rs); lg = str(rs.choice(LANGS, p=[0.5, 0.25, 0.25]))
        t = say(rs, r, lg, held)
        k = norm_txt(t)
        if k in seen and r["event"] != "unsupported" or (k in seen and rs.rand() < 0.7):
            continue
        seen.add(k); out.append(dict(text=t, lang=lg, rule=r))
    return out


def norm_txt(s):
    s = unicodedata.normalize("NFKC", str(s)).lower().translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789"))
    s = re.sub("[\u064b-\u0652\u0670\u200b-\u200f]", "", s).replace("ي", "ی").replace("ك", "ک")
    s = re.sub(r"(\d)\s*[:.]\s*(\d\d)\b", r"\1:\2", s)
    return re.sub(r"\s+", " ", re.sub(r"[^\w: ]", " ", s)).strip()


# =====================================================================================
# 2. checking a rule, and what the camera would do with it
# =====================================================================================
def clean_rule(d):
    """Keep only allowed slots and values. A wrong value becomes empty, so the camera never gets a rule it cannot run."""
    r = dict.fromkeys(SLOTS)
    if not isinstance(d, dict):
        return r
    for s in SLOTS:
        v = d.get(s)
        if isinstance(v, str):
            v = v.strip().lower()
            if s in ("seconds", "more_than") and re.fullmatch(r"\d+(\.0)?", v):
                v = int(float(v))
            if s in ("from", "to") and re.fullmatch(r"\d:\d\d", v):
                v = "0" + v
            if s == "to" and v == "24:00":
                v = "00:00"
        elif isinstance(v, float) and v == int(v):
            v = int(v)
        r[s] = v if not isinstance(v, (list, dict, bool)) and v in VALUES[s] else None
    if r["event"] == "unsupported":
        r = dict(dict.fromkeys(SLOTS), event="unsupported")
    if r["from"] == "closed" or r["from"] is None:
        r["to"] = None
    return r


def short(r):
    return {k: r[k] for k in SLOTS if r[k] is not None}


def question(r):
    """The system asks back when the rule cannot work yet."""
    if r["event"] == "loitering" and r["seconds"] is None:
        return "Kitni der rukne par alert doon?"
    if r["event"] == "crowd" and r["more_than"] is None:
        return "Kitne logon se zyada par alert doon?"
    return None


def mins(t):
    return int(t[:2]) * 60 + int(t[3:])


def fires(r, e):
    """Would this rule give an alert for this moment in front of the camera?"""
    if r["event"] in (None, "unsupported") or r["event"] != e["event"] or question(r):
        return False
    if r["place"] and r["place"] != e["place"]:
        return False
    if r["day"] and e["day"] not in (("saturday", "sunday") if r["day"] == "weekend" else (r["day"],)):
        return False
    if r["from"] == "closed":
        if not e["closed"]:
            return False
    elif r["from"]:
        a, b, t = mins(r["from"]), mins(r["to"] or "00:00"), e["t"]
        if not (a <= t < b if a < b else (t >= a or t < b)):
            return False
    if r["seconds"] and e["seconds"] < r["seconds"]:
        return False
    if r["more_than"] and e["people"] <= r["more_than"]:
        return False
    return not (r["except"] and r["except"] == e["who"])


def moments(r, rs, n=60):
    """Moments near the right rule: most details fit, some do not. This is where a wrong rule shows."""
    out = []
    for _ in range(n):
        ok = lambda p=0.85: rs.rand() < p
        t = rs.randint(1440)
        if r["from"] and r["from"] != "closed" and ok():
            a, b = mins(r["from"]), mins(r["to"]); t = (a + rs.randint(max(1, (b - a) % 1440))) % 1440
        s, m = r["seconds"] or 30, r["more_than"] or 5
        dy = r["day"] if r["day"] and r["day"] != "weekend" else "sunday"
        out.append(dict(event=r["event"] if ok(0.95) else EVENTS[rs.randint(12)], place=r["place"] if r["place"] and ok() else PLACES[rs.randint(10)], t=int(t), day=dy if ok() else DAYS[rs.randint(7)],
                        closed=bool(ok() if r["from"] == "closed" else (t >= 1320 or t < 540)), seconds=int(s * rs.choice([0.5, 1.2, 2, 4], p=[0.2, 0.4, 0.2, 0.2])),
                        people=int(max(1, m + rs.randint(-2, 5))), who=str(rs.choice(["visitor", "guard", "staff", "rider"], p=[0.7, 0.12, 0.1, 0.08]))))
    return out


def evaluate(gold, pred, seed=0):
    rs, n = np.random.RandomState(seed), len(gold)
    ex = np.array([g == p for g, p in zip(gold, pred)], float)
    tp = fp = fn = 0; per = {s: [0, 0] for s in SLOTS}; miss = should = false = quiet = 0
    for g, p in zip(gold, pred):
        for s in SLOTS:
            per[s][0] += g[s] == p[s]; per[s][1] += 1
            tp += g[s] is not None and g[s] == p[s]; fp += p[s] is not None and g[s] != p[s]; fn += g[s] is not None and g[s] != p[s]
        if g["event"] != "unsupported" and not question(g):
            for e in moments(g, rs):
                a, b = fires(g, e), fires(p, e)
                should += a; miss += a and not b; quiet += not a; false += b and not a
    b = np.random.RandomState(1); bs = [ex[b.randint(n, size=n)].mean() for _ in range(NBOOT)] if n else [0]
    ask = [(question(g) or "") == (question(p) or "") for g, p in zip(gold, pred) if question(g) or question(p)]
    return dict(n=n, exact=float(ex.mean()), exact_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], slot_f1=2 * tp / max(1, 2 * tp + fp + fn), event=per["event"][0] / max(1, n),
                slots={s: a / max(1, c) for s, (a, c) in per.items()}, missed_alerts=miss / max(1, should), false_alerts=false / max(1, quiet), n_should=int(should), n_quiet=int(quiet),
                question_ok=float(np.mean(ask)) if ask else None, n_question=len(ask))


# =====================================================================================
# 3. baseline 1: keywords and patterns written by hand
# =====================================================================================
KW_EVENT = [("unsupported", r"chehr|shakal|pehchan|naam bata|record|awaz|mausam|light|gana|sale|lock|recogni|weather|music|name of|چہر|شکل|ریکارڈ|موسم|لائٹ|نام"), ("camera_blocked", r"camera|کیمر"), ("climb", r"deewar|diwar|phalang|climb|wall|jumps|fence|دیوار|پھلانگ"),
            ("fire", r"\baag\b|dhua|dhuw|fire|smoke|آگ|دھو"), ("fight", r"lar[ae]|jhag|maar|fight|hits|punch|لڑ|جھگ|مار"), ("fall", r"\bgir|fall|collaps|گر"), ("animal", r"kutt|billi|janwar|\bdog|\bcat\b|animal|کت|بلی|جانور"),
            ("bag_left", r"\bbag\b|saman|thaila|lawaris|luggage|بیگ|سامان|تھیل"), ("vehicle", r"gar[i]|gaar|bike|motor|rickshaw|\bcar\b|vehicle|park(?:s|ed)\b|گاڑ|بائیک|موٹر|رکش"), ("door_open", r"khula|shutter|door|کھل|شٹر"),
            ("crowd", r"\blog\b|bande\b|rush|bheer|people|crowd|persons|customers|لوگ|بندے|رش|بھیڑ|افراد|گاہک"), ("loitering", r"ruk|khar[ae]|khad[ae]|stays|stand|wait|loiter|hang|رک|کھڑ"), ("enter", r"")]
KW_PLACE = [("counter", r"counter|gall[ae]|cash|کاؤنٹر|کاونٹر|گلے"), ("store_room", r"store|stock|storage|اسٹور|سٹور|سٹاک"), ("parking", r"parking|car park|پارکنگ"), ("roof", r"\bch+at|roof|چھت"), ("stairs", r"see[rd]h|stair|سیڑھ"), ("office", r"office|daftar|آفس|دفتر"),
            ("warehouse", r"goda|godow|warehouse|گودام|ویئر"), ("gate", r"\bgate|گیٹ"), ("street", r"gali|sarak|road|street|گلی|سڑک|روڈ"), ("shop", r"duka+n (?:men|mein|me|ke andar|k andar)|\bshop\b|دکان")]
KW_DAY = [("weekend", r"weekend|ویک"), ("monday", r"monday|peer|پیر"), ("tuesday", r"tuesday|mangal|منگل"), ("wednesday", r"wednesday|budh|بدھ"), ("thursday", r"thursday|jumer|جمعرات"), ("friday", r"friday|jum+a|jumay|جمع"), ("saturday", r"saturday|haft|ہفت"), ("sunday", r"sunday|itwa|اتوار")]


def keyword_rule(text):
    t = norm_txt(text); r = dict.fromkeys(SLOTS)
    first = lambda T: next((v for v, p in T if re.search(p, t)), None)
    r["event"] = first(KW_EVENT)
    if r["event"] == "unsupported":
        return r
    r["place"], r["day"] = first(KW_PLACE), first(KW_DAY)
    W = {w: str(n) for lg in LANGS for n, ws in NUM[lg].items() for w in ws if w not in ("no", "do", "das")}
    t2 = " ".join(W.get(w, w) for w in t.replace("do minute", "2 minute").split())
    m = re.search(r"(\d+) (sec|min|ghant|hour|سیکنڈ|منٹ|گھنٹ)", t2)
    if m:
        k = int(m[1]) * (1 if m[2] in ("sec", "سیکنڈ") else 60 if m[2] in ("min", "منٹ") else 3600)
        r["seconds"] = k if k in SECS else None
    if r["event"] == "crowd":
        m = re.search(r"(?:more than|over|above) (\d+)|(\d+) (?:se|سے)", t2); q = re.search(r"at least (\d+)|(\d+) (?:or more|ya |یا)", t2)
        r["more_than"] = int(m[1] or m[2]) if m else int(q[1] or q[2]) - 1 if q else None
    H = []
    for m in re.finditer(r"(?:(subah|subha|dopahar|sham|shaam|raat|rat|صبح|دوپہر|شام|رات) (?:ke |k |کے )?)?(\d{1,2})(?::(\d\d))? ?(baj\w*|bj\w*|am|pm|بجے)?", t2):
        if m[1] or m[4]:
            h = int(m[2]) % 24; pm = m[4] == "pm" or (m[1] or "") in ("dopahar", "sham", "shaam", "دوپہر", "شام") or ((m[1] or "") in ("raat", "rat", "رات") and 6 < h < 12)
            h = (h % 12) + (12 if pm else 0) if h <= 12 else h
            H.append(f"{h:02d}:{'30' if m[3] == '30' else '00'}")
    if re.search(r"band ho|clos|بند ہو", t):
        r["from"] = "closed"
    elif len(H) >= 2:
        r["from"], r["to"] = H[:2]
    elif H:
        r["from"], r["to"] = ("00:00", H[0]) if re.search(r"pehle|before|پہلے", t) else (H[0], "06:00")
    elif re.search(r"\bra+t\b|night|رات", t):
        r["from"], r["to"] = "22:00", "06:00"
    r["except"] = next((v for v, p in (("guard", r"guard|chowkidar|watchman|گارڈ|چوکیدار"), ("staff", r"staff|mulazim|worker|employee|اسٹاف|ملازم"), ("rider", r"rider|delivery|foodpanda|رائیڈر|ڈیلیوری")) if re.search(p, t)), None)
    r["notify"] = next((v for v, p in (("whatsapp", r"whats|واٹس"), ("siren", r"siren|alarm|سائرن|الارم"), ("call", r"\bcall\b|phone|کال|فون")) if re.search(p, t)), None)
    return clean_rule(r)


# =====================================================================================
# 4. models with one output per slot: TF-IDF + SVM, XLM-R, SIRA-mini
# =====================================================================================
CLS = {s: [None] + VALUES[s] for s in SLOTS}
CIX = {s: {v: i for i, v in enumerate(CLS[s])} for s in SLOTS}


def labels_of(D):
    return np.array([[CIX[s][d["rule"][s]] for s in SLOTS] for d in D])


def to_rules(P):
    return [clean_rule({s: CLS[s][int(p[j])] for j, s in enumerate(SLOTS)}) for p in P]


def svm_model(train, tests):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion
    from sklearn.svm import LinearSVC
    v = FeatureUnion([("w", TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True, token_pattern=r"(?u)[\w:]+")), ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True))])
    X, Y = v.fit_transform([norm_txt(d["text"]) for d in train]), labels_of(train)
    T = {k: v.transform([norm_txt(d["text"]) for d in D]) for k, D in tests.items()}
    P = {k: np.zeros((len(D), len(SLOTS)), int) for k, D in tests.items()}
    for j in range(len(SLOTS)):
        m = LinearSVC(C=1.0).fit(X, Y[:, j])
        for k in tests:
            P[k][:, j] = m.predict(T[k])
    return {k: to_rules(p) for k, p in P.items()}


def slot_heads(torch, dim):
    """For every slot: look at the letters (or word pieces) that matter for it, then choose a value."""
    class Heads(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.att = torch.nn.Linear(dim, len(SLOTS)); s.out = torch.nn.ModuleList([torch.nn.Linear(dim, len(CLS[k])) for k in SLOTS])

        def forward(s, h, mask):
            a = s.att(h).float().masked_fill(~mask.bool().unsqueeze(-1), -1e4).softmax(1)
            z = torch.einsum("bls,bld->bsd", a.to(h.dtype), h)
            return [f(z[:, j]) for j, f in enumerate(s.out)]
    return Heads()


def fit_heads(torch, net, batch, train, val, epochs, bs, groups, dev, tag, smooth=0.0):
    """Shared training loop. The epoch with the best exact match on validation is kept."""
    amp = (lambda: torch.autocast("cuda", dtype=torch.float16)) if dev == "cuda" else contextlib.nullcontext
    Y, F = labels_of(train), torch.nn.functional
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = epochs * math.ceil(len(train) / bs); warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.02, (steps - s) / max(1, steps - warm)))
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda"); rs = np.random.RandomState(0); best, curve = (-1, None, 0), []

    def predict(D):
        net.eval(); P = []
        with torch.no_grad():
            for i in range(0, len(D), 128):
                with amp():
                    o = net(*batch([d["text"] for d in D[i:i + 128]]))
                P.append(np.stack([x.float().argmax(-1).cpu().numpy() for x in o], 1))
        return np.concatenate(P)
    for ep in range(epochs):
        net.train(); perm = rs.permutation(len(train)); tl = []
        for i in range(0, len(train), bs):
            ix = perm[i:i + bs]; y = torch.tensor(Y[ix], device=dev)
            with amp():
                o = net(*batch([train[j]["text"] for j in ix]))
            loss = sum(F.cross_entropy(x.float(), y[:, j], label_smoothing=smooth) for j, x in enumerate(o))
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step(); tl.append(loss.item())
        P = to_rules(predict(val)); a = float(np.mean([p == d["rule"] for p, d in zip(P, val)])); curve.append(dict(epoch=ep + 1, loss=float(np.mean(tl)), val_exact=a))
        if ep % max(1, epochs // 6) == 0 or ep == epochs - 1:
            log(f"    {tag} epoch {ep + 1}/{epochs} loss {np.mean(tl):.3f} val exact {100 * a:.1f}%")
        if a > best[0]:
            best = (a, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, ep + 1)
    net.load_state_dict(best[1])
    return predict, dict(best_val_exact=best[0], best_epoch=best[2], curve=curve)


def xlmr_model(train, val, tests, dev, mid):
    import torch
    from transformers import AutoTokenizer, AutoModel
    torch.manual_seed(0); tok = AutoTokenizer.from_pretrained(mid)

    class Net(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.enc = AutoModel.from_pretrained(mid).float(); s.heads = slot_heads(torch, s.enc.config.hidden_size)

        def forward(s, ids, mask):
            return s.heads(s.enc(input_ids=ids, attention_mask=mask).last_hidden_state, mask)

    def batch(T):
        b = tok(T, padding=True, truncation=True, max_length=96, return_tensors="pt"); return b["input_ids"].to(dev), b["attention_mask"].to(dev)
    net = Net().to(dev)
    predict, info = fit_heads(torch, net, batch, train, val, XLMR_EPOCHS, XLMR_BS, [dict(params=net.enc.parameters(), lr=XLMR_LR), dict(params=net.heads.parameters(), lr=1e-3)], dev, "XLM-R")
    info["params"] = int(sum(p.numel() for p in net.parameters())); out = {k: to_rules(predict(D)) for k, D in tests.items()}
    del net; free(dev)
    return out, info


MINI_DIM, MINI_DIL, MINI_LEN = 128, [1, 2, 4, 8, 1, 2], 200


def mini_model(train, val, tests, dev, epochs, tag, export=None):
    """SIRA-mini: reads letters, so odd spellings are no problem. Small enough for a phone, a browser or a Raspberry Pi."""
    import torch
    torch.manual_seed(0); F = torch.nn.functional
    chars = [c for c, n in collections.Counter(c for d in train for c in norm_txt(d["text"])).most_common() if n >= 3]; cid = {c: i + 2 for i, c in enumerate(chars)}

    class Net(torch.nn.Module):
        def __init__(s):
            super().__init__(); D = MINI_DIM
            s.emb = torch.nn.Embedding(len(chars) + 2, D, padding_idx=0)
            s.conv = torch.nn.ModuleList([torch.nn.Conv1d(D, D, 5, padding=2 * d, dilation=d) for d in MINI_DIL])
            s.norm = torch.nn.ModuleList([torch.nn.LayerNorm(D) for _ in MINI_DIL]); s.heads = slot_heads(torch, D); s.drop = torch.nn.Dropout(0.1)

        def forward(s, ids, mask):
            m = mask.unsqueeze(-1).float(); h = s.emb(ids) * m
            for c, n in zip(s.conv, s.norm):
                h = (h + s.drop(F.relu(c(n(h).transpose(1, 2)).transpose(1, 2)))) * m
            return s.heads(h, mask)

    def batch(T):
        X = [[cid.get(c, 1) for c in norm_txt(t)[:MINI_LEN]] or [1] for t in T]; n = max(map(len, X))
        ids = torch.tensor([x + [0] * (n - len(x)) for x in X], device=dev); return ids, (ids > 0).long()
    net = Net().to(dev)
    predict, info = fit_heads(torch, net, batch, train, val, epochs, MINI_BS, [dict(params=net.parameters(), lr=MINI_LR)], dev, tag, smooth=0.02)
    info["params"] = int(sum(p.numel() for p in net.parameters())); out = {k: to_rules(predict(D)) for k, D in tests.items()}
    if export:
        W = {}
        for k, v in net.state_dict().items():                # 8 bits per number, one scale per tensor row
            a = v.float().cpu().numpy(); b = a.reshape(a.shape[0], -1); sc = np.maximum(np.abs(b).max(1), 1e-8) / 127
            W[k] = dict(shape=list(a.shape), scale=[float(x) for x in sc], data=base64.b64encode(np.round(b / sc[:, None]).astype(np.int8).tobytes()).decode())
        json.dump(dict(chars=chars, dim=MINI_DIM, dil=MINI_DIL, maxlen=MINI_LEN, slots=SLOTS, classes=CLS, weights=W), open(export, "w", encoding="utf-8"), ensure_ascii=False)
        net.load_state_dict({k: torch.tensor((np.frombuffer(base64.b64decode(w["data"]), np.int8).reshape(w["shape"][0], -1) * np.array(w["scale"])[:, None]).reshape(w["shape"]), dtype=torch.float) for k, w in W.items()})
        out = {k: to_rules(predict(D)) for k, D in tests.items()}     # the numbers in the table are those of the exported 8-bit model
        info["file_mb"] = os.path.getsize(export) / 1e6
    del net; free(dev)
    return out, info


# =====================================================================================
# 5. LLM: writes the rule as JSON; LoRA is written out by hand (no extra library)
# =====================================================================================
SYS_SHORT = "Turn the shop owner's sentence (Roman Urdu, Urdu or English) into a camera rule. Answer with JSON only."
SYS_LONG = f"""You turn a shop owner's sentence (Roman Urdu, Urdu or English) into a camera rule. Answer with one JSON object only, no explanation.
Allowed keys. Leave a key out if the owner did not say it.
"event" (always present): {", ".join(EVENTS)}. loitering = a person stays or stands somewhere; enter = a person comes or is seen; crowd = many people; bag_left = bag left behind; door_open = door left open. unsupported = anything else, and everything that needs a person's identity, face, name, voice or mood.
"place": {", ".join(PLACES)}
"from", "to": 24 hour clock, "HH:MM". "after 11 pm" is from "23:00" to "06:00". "before 7 am" is from "00:00" to "07:00". "at night" without an hour is from "22:00" to "06:00". When the shop is closed: "from": "closed" and no "to".
"day": {", ".join(DAYS)}
"seconds": how long it must last, as a number of seconds
"more_than": number of people. "more than 5" is 5. "5 or more" is 4.
"except": {", ".join(EXC)} (people who must not cause an alert)
"notify": {", ".join(NOTIFY)}. Leave out for a normal alert or message in the app."""


class RuleLLM:
    def __init__(self, model_id, dev):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch, self.dev, self.id = torch, dev, model_id
        self.tok = AutoTokenizer.from_pretrained(model_id)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dt = torch.float16 if dev == "cuda" else torch.float32
        try:
            self.m = AutoModelForCausalLM.from_pretrained(model_id, dtype=dt)
        except TypeError:
            self.m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dt)
        self.m.to(dev)
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.lora, self.on = [], True; outer = self
        e = self.tok.convert_tokens_to_ids("<|im_end|>"); self.end = e if isinstance(e, int) and e >= 0 and e != self.tok.unk_token_id else self.tok.eos_token_id

        class LoRA(torch.nn.Module):
            def __init__(s, base, r=16, alpha=32):
                super().__init__(); s.base, s.scale = base, alpha / r
                s.a = torch.nn.Parameter(torch.randn(r, base.in_features, device=dev, dtype=torch.float32) / math.sqrt(r) * 0.1); s.b = torch.nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))

            def forward(s, x):
                y = s.base(x)
                return y + (torch.nn.functional.linear(torch.nn.functional.linear(x.float(), s.a), s.b) * s.scale).to(y.dtype) if outer.on else y
        torch.manual_seed(0)
        for mod in list(self.m.modules()):
            for nm in ("q_proj", "v_proj"):
                if isinstance(getattr(mod, nm, None), torch.nn.Linear):
                    l = LoRA(getattr(mod, nm)); setattr(mod, nm, l); self.lora += [l.a, l.b]

    def chat(self, system, text, shots=()):
        msg = [dict(role="system", content=system)]
        for d in shots:
            msg += [dict(role="user", content=d["text"]), dict(role="assistant", content=json.dumps(short(d["rule"])))]
        msg.append(dict(role="user", content=text))
        try:
            return self.tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except Exception:
            return self.tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)

    def answer(self, D, lora, system, shots=(), bs=24):
        t = self.torch; self.on = lora; self.m.eval(); self.tok.padding_side = "left"; R, raw = [None] * len(D), [None] * len(D)
        order = sorted(range(len(D)), key=lambda i: len(D[i]["text"])); t0 = time.time()
        with t.no_grad():
            for i in range(0, len(D), bs):
                ix = order[i:i + bs]
                b = self.tok([self.chat(system, D[j]["text"], shots) for j in ix], padding=True, return_tensors="pt", add_special_tokens=False).to(self.dev)
                o = self.m.generate(input_ids=b["input_ids"], attention_mask=b["attention_mask"], max_new_tokens=8 if QUICK else 110, do_sample=False, pad_token_id=self.tok.pad_token_id, eos_token_id=self.end)
                for j, s in zip(ix, self.tok.batch_decode(o[:, b["input_ids"].shape[1]:], skip_special_tokens=True)):
                    raw[j] = s.strip(); m = re.search(r"\{.*?\}", s, re.S)
                    try:
                        R[j] = clean_rule(json.loads(m[0]))
                    except Exception:
                        R[j] = clean_rule(None)
        self.on = True
        return R, raw, (time.time() - t0) / max(1, len(D))

    def train(self, D, epochs):
        t = self.torch; self.on = True
        if self.dev == "cuda":
            self.m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.m.train(); X = []
        for d in D:
            p = self.tok(self.chat(SYS_SHORT, d["text"]), add_special_tokens=False)["input_ids"]
            X.append((p, self.tok(json.dumps(short(d["rule"])), add_special_tokens=False)["input_ids"] + [self.end]))
        opt = t.optim.AdamW(self.lora, lr=LLM_LR, weight_decay=0.0); steps = epochs * math.ceil(len(X) / LLM_BS); warm = max(1, steps // 20)
        sched = t.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.05, (steps - s) / max(1, steps - warm)))
        scaler = t.amp.GradScaler("cuda", enabled=self.dev == "cuda"); rs, t0, s, curve, acc = np.random.RandomState(0), time.time(), 0, [], []
        info = lambda: dict(steps=s, planned_steps=steps, minutes=(time.time() - t0) / 60, curve=curve)
        for _ in range(epochs):
            perm, bats = rs.permutation(len(X)), []
            for i in range(0, len(X), LLM_BS * 16):
                ch = sorted(perm[i:i + LLM_BS * 16], key=lambda j: len(X[j][0])); bats += [ch[j:j + LLM_BS] for j in range(0, len(ch), LLM_BS)]
            for bi in rs.permutation(len(bats)):
                if time.time() - t0 > LLM_MAX_MIN * 60:
                    log("  LLM: time limit reached, training stopped here"); break
                B = [X[j] for j in bats[bi]]; n = max(len(a) + len(c) for a, c in B)
                ids = t.tensor([a + c + [self.tok.pad_token_id] * (n - len(a) - len(c)) for a, c in B], device=self.dev)
                att = t.tensor([[1] * (len(a) + len(c)) + [0] * (n - len(a) - len(c)) for a, c in B], device=self.dev)
                lab = t.tensor([[-100] * len(a) + c + [-100] * (n - len(a) - len(c)) for a, c in B], device=self.dev)
                h = self.m.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]; k = lab[:, 1:] != -100
                loss = t.nn.functional.cross_entropy(self.m.lm_head(h[k].to(self.m.lm_head.weight.dtype)).float(), lab[:, 1:][k])
                opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); t.nn.utils.clip_grad_norm_(self.lora, 1.0); scaler.step(opt); scaler.update(); sched.step()
                s += 1; acc.append(loss.item())
                if not math.isfinite(acc[-1]):
                    raise RuntimeError(f"loss is not a number at step {s}")
                if s % 100 == 0 or s == steps:
                    curve.append(dict(step=s, loss=float(np.mean(acc[-100:])))); log(f"  {self.id} step {s}/{steps} loss {curve[-1]['loss']:.4f} ({(time.time() - t0) / 60:.0f} min)")
        self.m.eval()
        if self.dev == "cuda":
            self.m.gradient_checkpointing_disable()
        return info()


def build_fake(texts, kind, out_dir):
    """Sandbox only: tiny random models."""
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, BertConfig, BertModel, Qwen3Config, Qwen3ForCausalLM
    os.makedirs(out_dir, exist_ok=True)
    tk = Tokenizer(models.BPE(unk_token="[UNK]")); tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    from tokenizers import decoders
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=1500, special_tokens=["[PAD]", "[UNK]", "<|im_end|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]", eos_token="<|im_end|>")
    if kind == "cls":
        BertModel(BertConfig(vocab_size=len(tok), hidden_size=64, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128, max_position_embeddings=256)).save_pretrained(out_dir)
    else:
        tok.chat_template = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}assistant:"
        Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok), hidden_size=96, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, head_dim=48, intermediate_size=192, max_position_embeddings=2048)).save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    return out_dir


# =====================================================================================
# 6. free writing: each card has a number, the card is the right answer
# =====================================================================================
CARDS = json.loads('''[{"event":"enter","place":"parking","notify":"whatsapp"},{"event":"fight","place":"shop"},{"event":"vehicle","from":"18:00","to":"06:00","day":"monday","notify":"siren"},{"event":"enter","from":"01:30","to":"03:30","except":"guard","notify":"call"},{"event":"bag_left","from":"05:00","to":"06:00"},{"event":"crowd","place":"office","from":"closed","more_than":6,"except":"guard","notify":"whatsapp"},{"event":"unsupported"},{"event":"bag_left","place":"office"},{"event":"crowd","from":"16:00","to":"04:00","more_than":8},{"event":"crowd","place":"office","from":"05:00","to":"15:00","more_than":5,"except":"rider"},{"event":"climb","place":"warehouse","day":"monday"},{"event":"unsupported"},{"event":"fight","place":"warehouse","day":"thursday"},{"event":"bag_left","place":"stairs","from":"02:00","to":"06:00"},{"event":"enter","from":"23:00","to":"04:00","notify":"whatsapp"},{"event":"camera_blocked","place":"counter","from":"18:00","to":"06:00"},{"event":"door_open","from":"02:30","to":"06:00"},{"event":"fight","place":"gate"},{"event":"bag_left","place":"warehouse","from":"04:00","to":"12:00"},{"event":"bag_left","place":"store_room","from":"13:00","to":"02:00","day":"wednesday"},{"event":"fall","place":"stairs","from":"closed"},{"event":"fall","place":"office","from":"03:00","to":"15:00"},{"event":"fire","place":"store_room"},{"event":"fire","place":"street","from":"00:30","to":"06:00","day":"friday","notify":"whatsapp"},{"event":"door_open","place":"warehouse","seconds":1200},{"event":"climb","place":"gate","from":"18:00","to":"06:00","day":"monday"},{"event":"camera_blocked","from":"23:00","to":"06:00"},{"event":"loitering","from":"13:30","to":"16:30","seconds":15,"notify":"call"},{"event":"fight","place":"warehouse","from":"22:30","to":"06:00"},{"event":"unsupported"},{"event":"fight","notify":"whatsapp"},{"event":"crowd","place":"stairs","from":"closed","more_than":8,"except":"guard"},{"event":"enter","place":"office","except":"staff"},{"event":"fall","place":"counter","from":"20:00","to":"22:00","notify":"call"},{"event":"loitering","place":"counter","seconds":3600,"except":"staff"},{"event":"loitering","place":"office","from":"closed","seconds":30},{"event":"crowd","place":"shop","more_than":2},{"event":"climb","place":"roof","except":"staff"},{"event":"animal","from":"00:00","to":"09:00"},{"event":"fight","place":"warehouse","from":"22:00","to":"06:00"},{"event":"enter","except":"rider"},{"event":"fire","place":"street"},{"event":"enter","from":"closed"},{"event":"loitering","from":"16:00","to":"21:00","seconds":7200,"except":"staff","notify":"siren"},{"event":"unsupported"},{"event":"loitering","place":"shop","seconds":180,"except":"rider"},{"event":"bag_left","place":"stairs"},{"event":"vehicle","place":"street","from":"closed","seconds":120,"notify":"call"},{"event":"enter","from":"22:00","to":"06:00","notify":"whatsapp"},{"event":"enter","day":"sunday","notify":"call"},{"event":"enter","place":"roof","from":"19:00","to":"06:00"},{"event":"enter","from":"23:30","to":"06:00","notify":"whatsapp"},{"event":"crowd","place":"roof","from":"05:30","to":"18:00","more_than":20},{"event":"enter","place":"store_room","except":"guard"},{"event":"camera_blocked","place":"store_room","notify":"call"},{"event":"fall","from":"00:00","to":"07:00","notify":"whatsapp"},{"event":"crowd","from":"22:00","to":"06:00","more_than":3},{"event":"loitering","place":"stairs","seconds":10,"except":"guard"},{"event":"loitering","place":"gate","from":"closed","seconds":300},{"event":"loitering","place":"store_room","from":"19:30","to":"06:00","seconds":1200},{"event":"door_open","place":"gate","from":"21:30","to":"06:00","day":"thursday","seconds":5},{"event":"crowd","place":"warehouse","from":"21:30","to":"06:00","day":"friday","more_than":7},{"event":"fight","from":"closed"},{"event":"fire","from":"13:00","to":"21:00"},{"event":"camera_blocked","place":"street","from":"01:00","to":"14:00","notify":"siren"},{"event":"vehicle","from":"18:00","to":"06:00","seconds":10},{"event":"climb","place":"street","from":"19:00","to":"00:00"},{"event":"door_open","place":"warehouse","seconds":120,"notify":"whatsapp"},{"event":"enter","place":"gate"},{"event":"bag_left","place":"store_room","day":"saturday"},{"event":"loitering","place":"stairs","seconds":180,"except":"guard"},{"event":"crowd","place":"street","from":"22:00","to":"06:00"},{"event":"door_open","place":"office","notify":"siren"},{"event":"fire","from":"00:00","to":"09:00"},{"event":"camera_blocked","from":"02:00","to":"06:00","day":"weekend"},{"event":"fall","place":"street","from":"22:30","to":"06:00"},{"event":"bag_left","place":"street","from":"07:00","to":"15:30"},{"event":"fall","from":"00:00","to":"07:00","day":"weekend"},{"event":"climb","from":"18:30","to":"06:00","except":"staff"},{"event":"bag_left","from":"18:00","to":"03:00","notify":"whatsapp"},{"event":"unsupported"},{"event":"door_open","place":"shop","seconds":600,"notify":"siren"},{"event":"loitering","from":"11:00","to":"13:00","except":"guard"},{"event":"unsupported"},{"event":"enter","place":"warehouse","from":"01:30","to":"06:00"},{"event":"climb","from":"20:00","to":"06:00","day":"monday","notify":"whatsapp"},{"event":"bag_left","place":"shop","notify":"siren"},{"event":"unsupported"},{"event":"fire","from":"22:00","to":"06:00"},{"event":"loitering","seconds":5,"except":"guard"},{"event":"crowd","place":"gate","from":"21:30","to":"06:00","more_than":10},{"event":"crowd","from":"03:00","to":"13:00","day":"friday","except":"guard"},{"event":"crowd","more_than":20},{"event":"fire","place":"store_room","from":"01:30","to":"06:00"},{"event":"bag_left","place":"store_room","from":"00:30","to":"06:00"},{"event":"fall","place":"roof","from":"22:00","to":"06:00","day":"saturday"},{"event":"fire","from":"12:00","to":"21:00"},{"event":"fight","place":"roof","from":"22:00","to":"06:00"},{"event":"enter","place":"shop","from":"21:00","to":"06:00"},{"event":"animal","place":"store_room","from":"03:00","to":"07:00","notify":"whatsapp"},{"event":"door_open","place":"gate","from":"21:00","to":"06:00","seconds":3600},{"event":"loitering","place":"gate","from":"01:00","to":"06:00","seconds":20,"notify":"siren"},{"event":"camera_blocked","place":"office","notify":"whatsapp"},{"event":"unsupported"},{"event":"climb","place":"warehouse","day":"weekend","notify":"whatsapp"},{"event":"crowd","place":"gate","more_than":1,"except":"staff","notify":"siren"},{"event":"fall","day":"thursday"},{"event":"loitering","place":"office","from":"22:00","to":"06:00","day":"wednesday","seconds":120,"except":"guard"},{"event":"vehicle","from":"00:00","to":"06:00"},{"event":"enter","place":"warehouse","from":"00:00","to":"07:00","except":"staff"},{"event":"fall","place":"roof","from":"closed","day":"tuesday"},{"event":"unsupported"},{"event":"loitering","place":"warehouse","from":"23:00","to":"06:00","seconds":3600,"except":"rider","notify":"call"},{"event":"enter","place":"street","from":"00:00","to":"06:00","except":"guard"},{"event":"door_open","place":"shop","from":"13:00","to":"23:00"},{"event":"enter","place":"store_room"},{"event":"loitering","place":"roof","seconds":900,"notify":"siren"},{"event":"loitering","place":"store_room","from":"04:00","to":"17:00","seconds":15,"except":"staff","notify":"siren"},{"event":"fall","day":"saturday","notify":"whatsapp"},{"event":"camera_blocked","place":"counter","notify":"whatsapp"},{"event":"fall","from":"19:30","to":"06:00"},{"event":"climb","place":"roof","from":"03:00","to":"09:00","notify":"call"},{"event":"loitering","place":"store_room","from":"22:00","to":"06:00","seconds":900},{"event":"vehicle","place":"gate"},{"event":"enter","place":"street"},{"event":"crowd","place":"gate","from":"07:00","to":"20:00","more_than":3,"except":"guard"},{"event":"door_open","place":"shop","from":"closed","notify":"siren"},{"event":"enter","from":"23:00","to":"06:00"},{"event":"crowd","place":"warehouse","more_than":5},{"event":"camera_blocked","notify":"whatsapp"},{"event":"climb","place":"warehouse","from":"00:00","to":"10:00","day":"sunday"},{"event":"crowd","place":"office","from":"22:30","to":"06:00","more_than":20},{"event":"unsupported"},{"event":"crowd","place":"parking","from":"22:00","to":"06:00","more_than":6},{"event":"fight","place":"street","day":"tuesday"},{"event":"bag_left","place":"warehouse","from":"21:30","to":"06:00","notify":"call"},{"event":"crowd","place":"store_room","from":"23:30","to":"11:30","more_than":12},{"event":"loitering","place":"roof","from":"00:00","to":"05:00","seconds":3600,"except":"guard","notify":"siren"},{"event":"loitering","seconds":300,"notify":"siren"},{"event":"fall","place":"office"},{"event":"animal","place":"stairs","from":"closed","day":"sunday","notify":"siren"},{"event":"loitering","place":"warehouse","from":"22:30","to":"06:00","seconds":300,"except":"staff"},{"event":"unsupported"},{"event":"fight","place":"counter","from":"closed"},{"event":"enter","place":"warehouse","day":"wednesday","except":"guard"},{"event":"loitering","place":"street","from":"14:00","to":"21:00","seconds":20,"except":"staff"},{"event":"climb","place":"roof","day":"thursday"},{"event":"enter","place":"roof","except":"guard"},{"event":"climb","place":"warehouse","from":"22:30","to":"06:00","except":"guard"},{"event":"camera_blocked","place":"shop"},{"event":"camera_blocked","place":"gate"},{"event":"crowd","place":"parking","from":"08:00","to":"12:00","more_than":15,"notify":"whatsapp"},{"event":"enter","from":"22:30","to":"06:00","notify":"siren"},{"event":"fight","place":"roof","day":"wednesday"},{"event":"crowd","place":"warehouse","from":"19:00","to":"06:00","more_than":7,"except":"guard"},{"event":"crowd","more_than":12},{"event":"door_open","day":"monday"},{"event":"climb","place":"warehouse","from":"19:30","to":"06:00","except":"staff"},{"event":"fight","from":"23:00","to":"06:00"},{"event":"animal","place":"parking","from":"22:00","to":"06:00"},{"event":"climb","from":"00:00","to":"06:00"},{"event":"vehicle","seconds":90,"notify":"whatsapp"},{"event":"loitering","place":"street","seconds":60,"except":"staff"},{"event":"enter","day":"tuesday","except":"staff"},{"event":"door_open","place":"shop","from":"19:30","to":"06:00","seconds":1200},{"event":"loitering","place":"parking","from":"00:00","to":"06:00","seconds":300,"except":"rider"},{"event":"animal","place":"roof"},{"event":"vehicle","place":"parking","seconds":300},{"event":"bag_left","place":"store_room","from":"00:00","to":"08:00"},{"event":"fire","from":"closed"},{"event":"loitering","from":"01:30","to":"06:00"},{"event":"unsupported"},{"event":"crowd","more_than":1},{"event":"animal","place":"office","from":"22:00","to":"06:00"},{"event":"animal","from":"12:30","to":"00:00"},{"event":"fire","place":"counter","from":"18:30","to":"06:00"},{"event":"vehicle","place":"parking","from":"22:00","to":"06:00"},{"event":"vehicle","notify":"call"},{"event":"fire","place":"counter","from":"21:30","to":"06:00"},{"event":"enter","place":"stairs","day":"friday","except":"staff"},{"event":"camera_blocked","place":"stairs","from":"closed"},{"event":"camera_blocked","place":"stairs","from":"closed","day":"friday"},{"event":"enter","place":"gate","from":"00:00","to":"06:00","except":"guard","notify":"whatsapp"},{"event":"fall","day":"sunday","notify":"call"},{"event":"animal","from":"07:30","to":"20:30"},{"event":"vehicle","place":"street","seconds":900,"notify":"call"},{"event":"animal","place":"stairs","from":"closed"},{"event":"fight","place":"parking","from":"closed","notify":"call"},{"event":"vehicle","seconds":1800},{"event":"animal","from":"16:00","to":"19:00"},{"event":"climb","place":"roof","from":"18:30","to":"06:00","day":"saturday","except":"guard"},{"event":"unsupported"},{"event":"vehicle","place":"gate","from":"21:30","to":"06:00","seconds":180},{"event":"camera_blocked","from":"13:00","to":"23:00","day":"friday"},{"event":"fire","place":"stairs","from":"16:00","to":"01:30","day":"saturday"},{"event":"vehicle","place":"parking","from":"20:00","to":"05:00","seconds":600},{"event":"unsupported"},{"event":"animal","place":"store_room","notify":"whatsapp"},{"event":"door_open","seconds":1800,"notify":"whatsapp"},{"event":"enter","place":"store_room","from":"closed"},{"event":"door_open","seconds":180,"notify":"call"},{"event":"crowd","place":"stairs","more_than":12,"notify":"whatsapp"},{"event":"crowd","from":"21:00","to":"06:00","more_than":4},{"event":"loitering","place":"shop","from":"00:30","to":"06:00","day":"monday","seconds":180},{"event":"camera_blocked","place":"warehouse","from":"00:30","to":"06:00"},{"event":"fire","place":"gate","day":"friday"},{"event":"vehicle","place":"parking","seconds":20},{"event":"fight","place":"street","from":"23:00","to":"06:00"},{"event":"crowd","place":"street","from":"13:00","to":"03:00","more_than":1},{"event":"loitering","place":"counter","seconds":300,"except":"staff","notify":"call"},{"event":"fire","place":"office","from":"22:30","to":"06:00"},{"event":"unsupported"},{"event":"fall","place":"store_room"},{"event":"bag_left","from":"00:00","to":"09:00"},{"event":"door_open","place":"office","from":"01:30","to":"06:00"}]''')


def read_free(txt):
    """Lines look like:  17 | raat 11 ke baad gate pe koi ruke to batao   (the number is the card number)"""
    D, bad, seen = [], [], set()
    for line in txt.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^\W*(?:\[.*?\][^|]*?)?(\d{1,3})\s*[|]\s*(.+?)\s*$", line)
        if not m or not 1 <= int(m[1]) <= len(CARDS) or len(norm_txt(m[2])) < 4:
            bad.append(line); continue
        c, t = int(m[1]), m[2]
        if (c, norm_txt(t)) in seen:
            continue
        seen.add((c, norm_txt(t)))
        lang = "ur" if len(re.findall("[\u0600-\u06ff]", t)) > len(re.findall("[A-Za-z]", t)) else "en" if len(set(norm_txt(t).split()) & set("the if when someone is a for tell and anyone after anybody my who what how did was of pm am let know this down please than".split())) >= 2 else "ro"
        D.append(dict(text=t, lang=lang, rule=dict(dict.fromkeys(SLOTS), **CARDS[c - 1]), card=c))
    return D, bad


# =====================================================================================
# 7. figures and report
# =====================================================================================
ORDER = ["keyword", "svm", "xlmr", "mini", "mini_plus", "llm_zero", "llm_shots", "small_lora", "llm_lora"]
LAB = dict(keyword="Keyword rules", svm="TF-IDF + SVM", xlmr="XLM-R, slot heads", mini="SIRA-mini", mini_plus="SIRA-mini, more data", llm_zero="Qwen3-4B, no training", llm_shots="Qwen3-4B, 8 examples", small_lora="Qwen3-0.6B + LoRA", llm_lora="Qwen3-4B + LoRA (SIRA)")
TESTN = dict(same="Same phrases", new="New wording", free="Free writing")
MAIN, GREY, INK = "#0f6e84", "#b9c4c9", "#1c2a30"


def jdefault(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


def save_zip(R):
    R["info"]["minutes"] = (time.time() - T_START) / 60
    json.dump(R, open(os.path.join(OUT, "results.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=jdefault)
    zp = os.path.join(DLD, "sira_results.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for dp, _, fs in os.walk(OUT):
            for f in fs:
                z.write(os.path.join(dp, f), os.path.relpath(os.path.join(dp, f), WORK))
    return zp


def figures(R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight", "text.color": INK, "axes.labelcolor": INK})
    M = [m for m in ORDER if m in R["models"]]; T = [t for t in ("same", "new", "free") if t in R["models"][M[0]]["tests"]]; key = T[-1]

    def one(fn, f):
        try:
            f(); plt.savefig(os.path.join(FIG, fn))
        except Exception as ex:
            log(f"  figure {fn} skip: {repr(ex)[:150]}")
        plt.close("all")

    def f_exact():
        fig, ax = plt.subplots(1, len(T), figsize=(3.1 * len(T) + 2.2, 0.36 * len(M) + 1.2), sharey=True)
        for a, t in zip(np.atleast_1d(ax), T):
            v = [100 * R["models"][m]["tests"][t]["exact"] for m in M]; ci = np.array([R["models"][m]["tests"][t]["exact_ci"] for m in M]) * 100
            a.barh(range(len(M)), v, 0.62, color=[MAIN if m == "llm_lora" else GREY for m in M]); a.hlines(range(len(M)), ci[:, 0], ci[:, 1], color=INK, lw=1)
            for i, x in enumerate(v):
                a.text(max(ci[i, 1], x) + 2, i, f"{x:.0f}", va="center")
            a.set_xlim(0, 114); a.set_title(f"{TESTN[t]} (n = {R['models'][M[0]]['tests'][t]['n']})", loc="left", fontsize=10); a.set_yticks(range(len(M)), [LAB[m] for m in M]); a.invert_yaxis() if a is np.atleast_1d(ax)[0] else None; a.set_xlabel("whole rule right, %")
    one("fig1_exact_match.png", f_exact)

    def f_slots():
        A = np.array([[100 * R["models"][m]["tests"][key]["slots"][s] for s in SLOTS] for m in M]); fig, ax = plt.subplots(figsize=(8.6, 0.4 * len(M) + 1)); ax.imshow(A, cmap="GnBu", vmin=40, vmax=115, aspect="auto")
        for i in range(len(M)):
            for j in range(len(SLOTS)):
                ax.text(j, i, f"{A[i, j]:.0f}", ha="center", va="center", color=INK)
        ax.set_xticks(range(len(SLOTS)), SLOTS); ax.set_yticks(range(len(M)), [LAB[m] for m in M]); ax.spines[:].set_visible(False); ax.tick_params(length=0); ax.set_title(f"Right answers per slot, % ({TESTN[key].lower()})", loc="left")
    one("fig2_slots.png", f_slots)

    def f_alerts():
        fig, ax = plt.subplots(1, 2, figsize=(8.8, 0.36 * len(M) + 1.2), sharey=True)
        for a, k, n in zip(ax, ("missed_alerts", "false_alerts"), ("Alerts missed, %", "False alerts, %")):
            v = [100 * R["models"][m]["tests"][key][k] for m in M]; b = a.barh(range(len(M)), v, 0.62, color=[MAIN if m == "llm_lora" else GREY for m in M]); a.bar_label(b, fmt="%.1f", padding=3); a.set_yticks(range(len(M)), [LAB[m] for m in M]); a.set_title(n, loc="left"); a.set_xlim(0, max(v) * 1.2 + 1)
        ax[0].invert_yaxis()
    one("fig3_alerts.png", f_alerts)

    def f_lang():
        L = [l for l in LANGS if l in R["models"][M[0]]["tests"][key]["by_lang"]]; fig, ax = plt.subplots(figsize=(7.4, 3.6)); ms = [m for m in ("svm", "mini_plus", "llm_shots", "llm_lora") if m in M]; cols = ["#d3dadd", "#9db4bd", "#5b93a3", MAIN]
        for k, m in enumerate(ms):
            b = ax.bar(np.arange(len(L)) + (k - (len(ms) - 1) / 2) * 0.2, [100 * R["models"][m]["tests"][key]["by_lang"][l]["exact"] for l in L], 0.18, color=cols[k], label=LAB[m]); ax.bar_label(b, fmt="%.0f", padding=2, fontsize=8)
        nm = dict(ro="Roman Urdu", ur="Urdu", en="English"); ax.set_xticks(range(len(L)), [f"{nm[l]}\n(n = {R['models'][M[0]]['tests'][key]['by_lang'][l]['n']})" for l in L]); ax.set_ylim(0, 112); ax.set_ylabel("whole rule right, %"); ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    one("fig4_language.png", f_lang)


def write_md(R):
    M = [m for m in ORDER if m in R["models"]]; T = [t for t in ("same", "new", "free") if t in R["models"][M[0]]["tests"]]
    p = lambda x: f"{100 * x:.1f}"; S = [f"# SIRA results ({SCRIPT_VERSION}{', QUICK TEST' if QUICK else ''})", "", f"Train {R['info']['n_train']} generated sentences, {R['info']['minutes']:.0f} min, errors: {R['info']['errors'] or 'none'}", ""]
    for t in T:
        S += [f"## {TESTN[t]}, n = {R['models'][M[0]]['tests'][t]['n']}", "", "| Model | Whole rule right % (95% CI) | Slot F1 % | Event % | Alerts missed % | False alerts % |", "|---|---|---|---|---|---|"]
        for m in M:
            d = R["models"][m]["tests"][t]; S.append(f"| {LAB[m]} | {p(d['exact'])} ({p(d['exact_ci'][0])} to {p(d['exact_ci'][1])}) | {p(d['slot_f1'])} | {p(d['event'])} | {p(d['missed_alerts'])} | {p(d['false_alerts'])} |")
        S.append("")
    open(os.path.join(OUT, "RESULTS.md"), "w", encoding="utf-8").write("\n".join(S)); print("\n".join(S), flush=True)


# =====================================================================================
# 8. run
# =====================================================================================
def main():
    for d in (OUT, FIG, DLD):
        os.makedirs(d, exist_ok=True)
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        dev = "cpu"
    if dev == "cpu" and not QUICK:
        raise SystemExit("STOP: the GPU is off. Choose Settings -> Accelerator -> GPU T4 x2 and run again.")
    free_set, bad = read_free(FREE)
    log(f"device {dev} | free writing: {len(free_set)}" + (f" | unread lines: {len(bad)} (listed in results.json)" if bad else ""))
    train = make_set(N_TRAIN, 1); seen = {norm_txt(d["text"]) for d in train}
    val = make_set(N_VAL, 2, avoid=seen); seen |= {norm_txt(d["text"]) for d in val}
    same = make_set(N_TEST, 3, avoid=seen); new = make_set(N_TEST, 4, held=True, avoid=seen)
    tests = dict(same=same, new=new)
    if free_set:
        tests["free"] = free_set
    both = set(norm_txt(d["text"]) for d in same + new) & seen
    R = dict(info=dict(version=SCRIPT_VERSION, quick=QUICK, n_train=len(train), n_val=len(val), overlap_train_test=len(both), free_unread_lines=bad, errors=[]), models={})
    log(f"sentences: train {len(train)}, val {len(val)}, same phrases {len(same)}, new wording {len(new)}, free writing {len(free_set)}")
    for k, D in dict(train=train[:300], **tests).items():
        json.dump(D, open(os.path.join(OUT, f"data_{k}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    PRED = {k: [dict(text=d["text"], gold=short(d["rule"])) for d in D] for k, D in tests.items()}

    def add(nm, P, info=None):
        d = dict(tests={}, **(info or {}))
        for k, D in tests.items():
            G = [x["rule"] for x in D]; e = evaluate(G, P[k]); e["by_lang"] = {}
            for lg in LANGS:
                ix = [i for i, x in enumerate(D) if x["lang"] == lg]
                if ix:
                    e["by_lang"][lg] = dict(n=len(ix), exact=float(np.mean([G[i] == P[k][i] for i in ix])))
            d["tests"][k] = e
            for i, r in enumerate(P[k]):
                PRED[k][i][nm] = short(r)
        R["models"][nm] = d
        json.dump(PRED, open(os.path.join(OUT, "predictions.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
        log(f"  {LAB[nm]}: whole rule right | " + " | ".join(f"{TESTN[k]} {100 * d['tests'][k]['exact']:.1f}%" for k in tests)); save_zip(R)

    def step(nm, f):
        try:
            f()
        except Exception as ex:
            import traceback
            R["info"]["errors"].append(f"{nm}: {repr(ex)[:300]}"); log(f"  {nm} FAILED: {repr(ex)[:300]}"); traceback.print_exc(limit=3); free(dev)

    log("1 keyword rules"); add("keyword", {k: [keyword_rule(d["text"]) for d in D] for k, D in tests.items()})
    log("2 TF-IDF + SVM"); step("svm", lambda: add("svm", svm_model(train, tests)))
    log("3 XLM-R"); fk = build_fake([d["text"] for d in train], "cls", os.path.join(WORK, "fake_cls")) if FAKE_MODELS else None
    step("xlmr", lambda: add("xlmr", *xlmr_model(train, val, tests, dev, fk or XLMR_ID)))
    log("4 SIRA-mini"); step("mini", lambda: add("mini", *mini_model(train, val, tests, dev, MINI_EPOCHS, "SIRA-mini")))

    def more():
        big = make_set(N_MINI, 11, avoid={norm_txt(d["text"]) for D in (val, same, new) for d in D}); log(f"  {len(big)} sentences made")
        add("mini_plus", *mini_model(big, val, tests, dev, max(1, MINI_EPOCHS // 2), "SIRA-mini, more data", export=os.path.join(OUT, "sira_mini.json")))
    step("mini_plus", more)
    fl = build_fake([d["text"] + json.dumps(short(d["rule"])) for d in train], "lm", os.path.join(WORK, "fake_lm")) if FAKE_MODELS else None

    def llm_part(mid, big):
        log(f"{'6' if big else '5'} {mid}"); llm = RuleLLM(fl or mid, dev)
        if big:
            shots, used = [], set()
            for d in train:                                  # 8 training examples: different events, all three languages
                if d["rule"]["event"] not in used and d["lang"] == LANGS[len(shots) % 3] and len(short(d["rule"])) >= 3 or (d["rule"]["event"] == "unsupported" and "unsupported" not in used and len(shots) == 7):
                    shots.append(d); used.add(d["rule"]["event"])
                if len(shots) == 8:
                    break
            for nm, sh in (("llm_zero", ()), ("llm_shots", shots)):
                P, raw, sec = {}, {}, 0
                for k, D in tests.items():
                    P[k], raw[k], sec = llm.answer(D, False, SYS_LONG, sh, bs=12)
                add(nm, P, dict(seconds_per_sentence=sec, raw=raw[list(tests)[-1]][:20]))
        tr = llm.train(train[:80] if QUICK else train, LLM_EPOCHS[mid]); P, raw, sec = {}, {}, 0
        for k, D in tests.items():
            P[k], raw[k], sec = llm.answer(D, True, SYS_SHORT)
        nm = "llm_lora" if big else "small_lora"; add(nm, P, dict(training=tr, seconds_per_sentence=sec, raw=raw[list(tests)[-1]][:20], lora_params=int(sum(p.numel() for p in llm.lora))))
        np.savez_compressed(os.path.join(OUT, f"{nm}.npz"), *[p.detach().cpu().numpy().astype(np.float16) for p in llm.lora])
        del llm; free(dev)
    step("small LLM", lambda: llm_part(LLM_SMALL, False)); free(dev)
    step("big LLM", lambda: llm_part(LLM_BIG, True)); free(dev)
    figures(R); R["info"]["finished"] = True; save_zip(R); write_md(R); zp = save_zip(R)
    log(f"DONE. Results file: {zp} ({os.path.getsize(zp) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
