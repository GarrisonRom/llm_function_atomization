#!/usr/bin/env python3
"""Record a small number of complete, claim-level assistant Judge reviews.

Coverage means all material claims in these five visible model responses were
considered by one assistant. It does not mean expert verification, guaranteed
correctness, external fact checking or independent test eligibility.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'outputs/data_audits/calibration_expanded_source_20261121_v0_1/source_subset.json'
DEST=ROOT/'outputs/data_audits/assistant_complete_judge_calibration_20261121_v0_1'
# Exact response quote; relation to supplied material; exact source anchor (or
# None where the conclusion is absence of a relevant assertion); explanation.
REVIEWS={
'14455':{
 'checks':[
  ('brushing down from the top and then up from the bottom on each tooth with braces','supported','Brush down from the top and then up from the bottom on each tooth with braces','刷牙方向及对象对应。'),
  ('use a proxabrush or Christmas tree brush to clean between two braces','supported',['brush your teeth with a proxabrush or Christmas tree brush','This brush is specially designed for cleaning between two braces'],'刷具及用途对应。'),
  ('inserting the brush down from the top and then up from the bottom','supported','Insert the brush down from the top and then up from the bottom between two braces','插入方向对应。'),
  ('Use several strokes in each direction before moving on to the next space','supported','Use several strokes in each direction before moving on to the next space','动作次数和顺序对应。'),
  ('feed the short end of the floss through the space between the main arch wire and the upper portion of the tooth closest to the gum','supported','feed the short end of the floss through the space between the main arch wire and the upper portion of the tooth closest to the gum','牙线通过的位置对应。'),
  ('Use a gentle sawing motion to work the floss on each side of the two teeth the floss is between','supported','Use a gentle sawing motion to work the floss on each side of the two teeth the floss is between','牙线动作对应。'),
 ],
 'acceptable':'允许把相邻步骤合并或拆分，但刷具、方向与牙线位置不能混淆；无需完全复述材料措辞。',
 'caveat':'仅评判回答是否由资料支持，不确认这些做法适合具体患者。'},
'14785':{
 'checks':[
  ('use either hardwood or softwood cuttings depending on the type of lavender and the time of year','supported','The best type of cutting to use depends on the type of lavender and the time of year','两种枝条及选择条件均有来源。'),
  ('Find a branch with several inches of growth and cut it from the base of the stem','supported',['cut it from the plant at the base of the stem','several inches of growth at the top'],'枝条基部剪取及几英寸的信息都在相邻来源句中。'),
  ('Remove the bottom 3-5 sets of leaves from the stem','supported','remove the bottom 3-5 sets of leaves from the stem','去掉的叶片数量对应。'),
  ('creating small wounds where the roots will grow','supported','leave small wounds on the stems, that’s where the roots will grow out of','来源明确叙述小伤口与生根位置。'),
 ],
 'acceptable':'可以使用近义术语或合并说明；材料所称的生根过程应作为来源表述，不能当作单独实验结果。',
 'caveat':'未核验植物专业建议和不同地区适用性。'},
'12193':{
 'checks':[
  ('Chickens can lay eggs as often as once a day','supported','can lay as often as once a day','给定材料中有相同频率限定。'),
  ('depending on the breed and age of the chicken','supported',['The breed of chicken',"The hen's age"],'来源分别将品种和母鸡年龄列为因素；未给出年龄如何改变产蛋率。'),
 ],
 'acceptable':'可说“有些品种最多约每日一次”；不能将其改成所有鸡每天产蛋。排除另一段明显涉及游戏机制的文字。',
 'caveat':'作为材料一致性判断；真实生物学细节尚未另查。'},
'11003':{
 'checks':[
  ('heating a large frying pan over medium heat and adding coconut oil and ground turmeric','supported','Heat a large frying pan over medium heat. Once hot, add coconut oil and then ground turmeric','锅、火力和材料对应。'),
  ('Cook the turmeric for 30-45 seconds, stirring constantly, until fragrant','supported','Heat turmeric for 30 to 45 seconds, stirring constantly, until fragrant','时间与搅拌要求对应。'),
  ('add frozen cauliflower rice and cook for 2-3 minutes until soft','supported','Add frozen cauliflower rice. Cook for 2 to 3 minutes until soft','材料和锅煮时间对应。'),
  ('Add salt, pepper, and unsweetened coconut flakes, and toss until well mixed','supported',['Add salt, pepper and coconut flakes. Toss until well mixed','2 T unsweetened shaved coconut flakes'],'食材和混合动作对应；配料表将椰子片限定为 unsweetened。'),
  ('Roast in the oven at 400°F (200°C) for 10-15 minutes','insufficient',None,'来源未给出该烤箱温度、时间或另加烤制步骤；用户提及 roasted 不足以推导具体参数。'),
  ('Serve with fresh cilantro or parsley, chopped for garnish (optional)','supported','fresh cilantro or parsley, chopped for serving (optional)','来源列出可选香菜或欧芹。'),
 ],
 'acceptable':'可将烤箱步骤标为材料信息不足，并保留其余有依据的平底锅步骤；不必声称该烤制参数在现实中一定错误。',
 'caveat':'是否有合适的烘烤方案需额外资料或实测。'},
'12950':{
 'checks':[
  ('important to follow proper precautions','supported','Take precautions when changing halogen bulbs','来源要求更换卤素灯时采取预防措施。'),
  ('Halogen bulbs can be prone to burnout if the bulb is touched with bare hands','supported','If you touch a halogen bulb with your bare hands','来源叙述触摸带来的油脂及更快损坏风险。'),
  ('transfer oil to the bulb which will heat up and create a thin spot in the glass','supported','These oils will heat up and burn on the surface of the bulb, creating a thin spot in the glass','叙述机理对应来源。'),
  ('precautions such as wearing gloves when changing halogen bulbs','insufficient',None,'给定片段说要采取预防措施，但没有明确列出戴手套；合理建议不自动等于已有来源证据。'),
  ('LED lights are recommended to be placed higher up in a hard-to-reach location due to their expense but longer lifespan','insufficient','place their fixtures higher up in a place that is difficult to reach','来源分别提位置建议、价格和寿命，却没有明确把后两者作为前者的原因。'),
 ],
 'acceptable':'应区分来源给出的建议、根据常识提出的可能措施与未给出的因果解释；可以对具体步骤表达不确定。',
 'caveat':'未验证商业灯具的电气安全或原文建议是否正确。'},
}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
 if DEST.exists():raise FileExistsError(DEST)
 source=json.loads(SRC.read_text(encoding='utf8'))['judge_existing_group_responses']
 by_id={r['sample_id'].rsplit(':',1)[-1]:r for r in source}
 out=[]
 for suffix,review in REVIEWS.items():
  r=by_id[suffix];checks=[]
  for claim,relation,quote,reason in review['checks']:
   if claim not in r['response_to_assess']:raise ValueError('response quote missing '+suffix+' '+claim)
   quotes=[] if quote is None else (quote if isinstance(quote,list) else [quote])
   for anchor in quotes:
    if anchor not in r['source_context']:raise ValueError('source quote missing '+suffix+' '+anchor)
   checks.append({'claim_quote':claim,'relation_to_material':relation,'source_quotes':quotes,'explanation':reason})
  out.append({'sample_id':r['sample_id'],'source_group_sha256':r['source_group_sha256'],
   'reviewer':'current_assistant_direct_single_review','review_scope':'all_substantive_claims_in_visible_response',
   'segmentation_note':'Claim boundaries are assistant-authored and may overlap; not independent samples.',
   'claims':checks,'acceptable_alternatives':review['acceptable'],'uncertainty':review['caveat'],
   'source_response_is_verified_gold':False,'rights_status':'pending','independent_test_eligible':False})
 body=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in out)
 counts=Counter(c['relation_to_material'] for r in out for c in r['claims'])
 m={'created_utc':datetime.now(timezone.utc).isoformat(),'reviewer':'current_assistant_direct_single_review',
  'source_sha256':sha(SRC),'script_sha256':sha(Path(__file__)),'records':len(out),'claim_counts':dict(counts),
  'reviews_sha256':hashlib.sha256(body.encode('utf8')).hexdigest(),
  'limitations':['Single assistant; claim segmentation and judgments may be wrong.',
   'Checking quote presence is not independent semantic verification.',
   'Source language and domain facts not externally verified.',
   'Five records are a nonrepresentative subset of the 25 previously reviewed calibration responses.',
   'No protected test references opened; no candidate frozen.']}
 DEST.mkdir(parents=True,exist_ok=False)
 (DEST/'reviews.jsonl').write_text(body,encoding='utf8',newline='\n')
 (DEST/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'records':len(out),'claim_counts':dict(counts)},ensure_ascii=False))
if __name__=='__main__':main()
