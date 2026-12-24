"""
train_offtopic.py  --  things people say that aren't car commands, for onepass.py

The one-pass model answers from its training sentences only. With 370 `none` sentences and almost no number among them,
it took any number for a fan level ("มา 5 คนครับ") and short unknown phrases for a car part. These sentences teach it
what to leave alone: small talk, errands, orders, prices, times, scores, games, and "open / close / more / less" said
about things that aren't in the car's list. CASUAL is the other side of the line: real commands worded like small talk,
without which the model starts to take those for small talk too. CASUAL_NUMBERS does the same for "make it 22".

NUMBERS are templates: {n} is a small number, {t} one in the range of a temperature, {b} a big one. Everything else is
used as written, once plain and once with a politeness word or a name in front or behind. Sentences that are in a test
or dev file are dropped (offtopic_commands).
"""
import glob
import os
import random
import re

NUMBERS = {
    "th": """
มากัน {n} คน | จองโต๊ะ {n} ที่ | ขอโต๊ะสำหรับ {n} คน | เอาน้ำเปล่า {n} ขวด | สั่งข้าวมันไก่ {n} จาน | ขอชาเย็น {n} แก้ว | ซื้อนมมา {n} กล่อง
เอาส้ม {n} โล | หมูปิ้ง {n} ไม้ | ขนมปัง {n} แถว | กาแฟร้อนแก้วละ {b} บาท | ทั้งหมด {b} บาท | ราคา {b} บาทแพงไปไหม | ทอนมา {b} บาท
โอนให้ {b} แล้วนะ | ติดเงินเขาอยู่ {b} บาท | ลดให้ {t} เปอร์เซ็นต์ | ค่าจอดชั่วโมงละ {t} บาท | เติมน้ำมัน {b} บาท | ค่าไฟเดือนนี้ {b} บาท
ตอนนี้ {n} ทุ่มแล้ว | นัดกัน {n} โมงเย็น | ตื่นตี {n} ทุกวัน | รถออก {n} โมงตรง | เลิกงาน {n} ทุ่ม | เปิดร้าน {n} โมงเช้า | อีก {t} นาทีถึง
อีก {n} นาทีเดี๋ยวลงไป | รอมา {t} นาทีแล้ว | อีก {n} ชั่วโมงถึงบ้าน | ขับมา {n} ชั่วโมงแล้ว | พัก {n} นาทีก่อน | วันที่ {t} เดือนหน้า | วันเกิดเขาวันที่ {t}
หยุดยาว {n} วัน | ลางาน {n} วัน | อีก {n} วันเงินเดือนออก | อีก {n} เดือนก็เรียนจบ | แต่งงานมา {n} ปีแล้ว | ลูกอายุ {n} ขวบ | ปีนี้อายุ {t} | น้องอายุ {t} ปี
อยู่ชั้น {n} | ลงที่ชั้น {n} | ห้อง {b} | ตึก {n} ห้องที่ {t} | บ้านเลขที่ {b} | อยู่ซอย {t} | หมู่บ้านเฟส {n} | ประตู {n} | ประตูทางออกที่ {n}
อีก {n} กิโลถึง | เหลืออีก {t} กิโล | ข้างหน้า {b} เมตร | ผ่านไป {n} ไฟแดง | เลี้ยวที่แยกที่ {n} | ออกช่อง {n} | ชิดเลน {n} | วิ่งเลน {n} ดีกว่า
จำกัดความเร็ว {b} | ขับ {b} เร็วไปไหม | โดนใบสั่ง {b} บาท | ที่จอดชั้น {n} โซน บี | สายรถเมล์ {t} | รถไฟขบวนที่ {t} | ชานชาลา {n} | เกต {t} | ที่นั่งแถว {t}
เบอร์โทรลงท้าย {b} | รหัสผ่านคือ {b} | เลขท้าย 2 ตัว {t} | งวดนี้ออก {t} | ถูกหวยเลข {b} | คิวที่ {t} | ได้คิว {n} | บัตรคิว {b}
ชนะ {n} ประตูต่อ 0 | แพ้ {n} ต่อ {n} | เสมอ {n} {n} | ครึ่งหลังยิงไป {n} ลูก | ได้เหรียญทอง {n} เหรียญ | วิ่งได้ {n} กิโลเมื่อเช้า | หนัก {b} กิโล | สูง {b} เซน
เกรดเทอมนี้ {n} | สอบได้ {t} คะแนน | ข้อ {n} ตอบอะไร | บทที่ {n} หน้า {t} | การบ้าน {n} ข้อ | เรียนคาบ {n} | อยู่ ม. {n} | {n} บวก {n} ได้เท่าไร | {t} คูณ {n} เท่ากับ {b}
{t} หารด้วย {n} | ครึ่งหนึ่งของ {b} | ตอนที่ {n} สนุกมาก | ซีซัน {n} มาเมื่อไหร่ | ดูจบไป {n} ตอน | ภาค {n} ดีกว่า | เลือกข้อ {n} | หมายเลข {n} | เบอร์ {b}
หมากตัวนี้ไป {n} | เดินเบี้ยไปช่อง {n} | ม้าไปบี {n} | เรือจากเอ {n} ไปเอ {n} | ย้ายควีนไปดี {n} | กินที่ซี {n} | โคนอยู่จี {n} | ขยับตัวที่ {n} ไปทางซ้าย | ตาที่ {n} | ทอยได้ {n} | ไพ่ {n} โพดำ
วางไว้ช่องที่ {n} | หยิบกล่องที่ {n} มา | ด่าน {n} ยากมาก | เลเวล {t} แล้ว | เก็บเหรียญ {t} เหรียญ | ตั้งปลุก {n} โมงครึ่ง | ปลุก {n} โมงด้วย | จับเวลา {t} นาที | เตือนอีก {n} นาที
กินยาหลังอาหาร {n} เม็ด | ความดัน {b} | ไข้ขึ้น {t} | หมอนัด {n} โมง | ไซส์ {n} | รองเท้าเบอร์ {t} | เสื้อ {n} ตัว | ถุงเท้า {n} คู่ | ของชิ้นที่ {n} หนักมาก
ใส่น้ำตาล {n} ช้อน | ต้ม {n} นาที | อบไว้ {t} นาที | ไข่ {n} ฟอง | ผัดไทย {n} ห่อ | ก๋วยเตี๋ยว {n} ชาม | เผ็ดน้อย {n} เผ็ดมาก {n} | น้ำแข็งเปล่า {n} แก้ว | ข้าวสวย {n} จาน
รูปที่ {n} สวยดี | ข้อความใหม่ {n} ข้อความ | สายไม่ได้รับ {n} สาย | ประชุมห้อง {n} | ลูกค้ามา {n} ราย | ส่งงานก่อนวันที่ {t} | พัสดุมา {n} กล่อง | สาขา {n} | ร้านมี {t} สาขา
หมา {n} ตัว | แมวออกลูก {n} ตัว | ต้นไม้ {n} ต้น | ผ่อน {n} เดือน | งวดที่ {t} | รุ่นปี {b} | แชร์กัน {n} คน | คนละ {b} | ไปกัน {n} คัน | รถชนกัน {n} คัน
""",
    "en": """
there are {n} of us | a table for {n} please | two coffees and {n} donuts | that's {b} dollars | it cost me {b} baht | {t} percent off today | I owe him {b}
it's {n} o'clock already | see you at {n} | the store closes at {n} | wake me up at {n} | set a timer for {t} minutes | we'll be there in {t} minutes | {n} more hours to go
we drove for {n} hours | it's on the {t}th | my son is {n} years old | she turned {t} last week | they've been married {t} years | {n} days off next week
he lives in room {b} | go up to level {n} | parking level {n} | building {n} | take exit {n} | the next turn is in {b} meters | {n} kilometers left | stay in lane {n} | platform {n} | gate {t} | bus number {t}
we won {n} nil | the score is {n} to {n} | he ran {t} kilometers | I weigh {b} pounds | page {t} of the book | question {n} is hard | chapter {n} | season {n} episode {t} | {n} plus {n} is what
what's {t} times {n} | half of {b} | my PIN ends in {n} | the last digits are {b} | number {n} in the queue | pick number {n} | option {n} looks good | roll a {n} | knight to b{n} | rook takes e{n} | move the pawn to d{n}
level {t} is so hard | {n} missed calls | {n} new emails | I have {n} meetings today | the report is due on the {t}th | shoe size {t} | {n} spoons of sugar | boil it for {n} minutes | {n} eggs and some milk
{n} dogs and a cat | row {t} seat {n} | {n} cars crashed up ahead | flight {b} | part {n} was better | take {n} pills after lunch
""",
}

PLAIN = {
    "th": """
ถึงไหนแล้ว | ใกล้ถึงหรือยัง | อีกไกลไหม | ไปทางไหนดี | เลี้ยวตรงไหน | ตรงไปเรื่อยๆ | เลี้ยวซ้ายข้างหน้า | กลับรถตรงโน้น | เข้าซอยนี้แหละ | ขึ้นทางด่วนเลย | ชิดขวาหน่อย
ถอยหลังช้าๆ | เดินไปทางขวา | เดินตรงไป | ก้าวไปข้างหน้า | ถอยไปหน่อย | ขยับไปทางซ้าย | วิ่งไปข้างหลัง | หมุนตัว | กระโดด | นั่งลง | ยืนขึ้น | หันหลัง | ไปข้างหน้า | ไปทางซ้าย | มาทางนี้
จอดรอแป๊บนึง | จอดข้างหน้าได้เลย | ที่จอดเต็มหมด | รถเยอะจัง | รถติดมาก | คันนั้นปาดหน้า | ขับดีๆ นะ | อย่าขับเร็ว | ไฟเขียวแล้ว | ไฟแดงนานมาก | ตำรวจอยู่ข้างหน้า | ถนนลื่นนะ
หิวหรือยัง | กินอะไรดี | อยากกินส้มตำ | ร้านนี้อร่อยมาก | แวะกินข้าวก่อนไหม | ไม่เอาผักชี | ขอเผ็ดๆ | ไม่ใส่น้ำแข็ง | ขอช้อนส้อมด้วย | เช็คบิล | เก็บเงินหน่อย | จ่ายบัตรได้ไหม | มีที่นั่งไหม | ห่อกลับบ้าน
อิ่มแล้ว | หิวน้ำ | น้ำแข็งละลายหมดแล้ว | ชานมไข่มุกหวานน้อย | กาแฟเย็นไม่ใส่นม | แกงจืดร้อนๆ | ปลาทอดกรอบ | ข้าวต้มกุ้ง | ไข่เจียวหมูสับ | ยำวุ้นเส้น | ผลไม้รวม
ร้านปิดแล้ว | ร้านเปิดหรือยัง | ปิดประตูบ้านหรือยัง | ปิดไฟห้องนอนด้วย | ปิดน้ำหรือยัง | ปิดคอมให้ที | ปิดทีวีหรือยัง | ปิดกล่องให้ด้วย | ปิดตาก่อน | ปิดบัญชี | ปิดเทอมแล้ว | ปิดถนนข้างหน้า | ปิดแอป
เปิดคอมอยู่ | เปิดตู้เสื้อผ้า | เปิดกล่องดูสิ | เปิดขวดให้ที | เปิดหนังสือหน้าแรก | เปิดไฟในบ้าน | เปิดเทอมวันไหน | เปิดร้านใหม่ | เปิดกระเป๋าดู | เปิดประตูบ้าน | เปิดแผนที่ | เปิดกล้อง | เปิดโหมดเครื่องบิน | เปิดเว็บ
เพิ่มเพื่อนใน LINE | เพิ่มลงตะกร้า | เพิ่มข้าวหน่อย | เพิ่มเงินเดือน | เพิ่มพริกอีก | เพิ่มอีกจาน | เพิ่มรายการ | ลดน้ำหนักอยู่ | ลดน้ำตาล | ลดความเร็วหน่อย | ลดหวาน | ลดเค็ม | ลดขนาดรูป | ขึ้นเงินเดือน | ขึ้นรถเลย | ลงรถตรงนี้ | ลงไปซื้อของ | ขึ้นบันได
ปรับเวลานัด | ปรับหน้าจอ | ปรับแผนใหม่ | ตั้งชื่อว่าอะไรดี | ตั้งใจเรียนนะ | เลื่อนนัด | เลื่อนไปอาทิตย์หน้า | ยกขึ้น | วางลง | หยิบให้หน่อย | ส่งของให้ที | ถือให้หน่อย | เอามานี่ | เอาไปเก็บ | โยนทิ้งไปเลย
แม่โทรมา | พ่ออยู่บ้านไหม | ลูกหลับแล้ว | น้องงอแง | เด็กๆ เป็นไงบ้าง | แฟนรออยู่ | เพื่อนจะมาด้วย | เจ้านายดุมาก | เขาไม่มาแล้ว | ใครโทรมา | บอกเขาว่าไม่ว่าง | เดี๋ยวโทรกลับ | ส่งไลน์ไปแล้ว | เขายังไม่ตอบ
เหนื่อยจัง | ง่วงนอน | ปวดหัว | เมื่อยขา | ปวดคอ | คันตา | ไอทั้งคืน | เป็นหวัด | ไม่สบายเหรอ | กินยาหรือยัง | หายดีแล้ว | ตกใจหมด | เบื่อมาก | สนุกดี | ดีใจด้วย | เสียใจด้วยนะ | โกรธเหรอ | ขำมาก | น่ารักจัง | สวยมาก
จริงเหรอ | ไม่จริงน่า | ใช่แล้ว | ไม่ใช่ | โอเค | ได้เลย | ไม่เอา | ไม่ได้หรอก | เข้าใจแล้ว | แล้วแต่เธอ | ก็ดีนะ | อะไรนะ | ว่าไงนะ | แป๊บนะ | เดี๋ยวก่อน | รอเดี๋ยว | ช่างมันเถอะ | ลืมไปเลย | นึกออกแล้ว | ขอโทษที | ไม่เป็นไรหรอก | สู้ๆ | บาย | ฝันดี | อรุณสวัสดิ์
พรุ่งนี้หยุดไหม | วันจันทร์มีสอบ | อาทิตย์หน้าไปเที่ยวกัน | ไปทะเลดีไหม | จองโรงแรมหรือยัง | ตั๋วเครื่องบินแพง | ลืมพาสปอร์ต | กระเป๋าอยู่ท้ายรถ | ซื้อของฝากด้วย | ไปวัดกัน | ไปตลาด | แวะห้างหน่อย
ใครชนะ | ทีมไหนเก่งกว่า | ดูบอลไหม | หนังเรื่องนี้ดีไหม | ใครแสดง | จบแบบไหน | พระเอกหล่อมาก | เกมนี้ยากจัง | เธอโกงนี่ | ตาฉันแล้ว | เริ่มเกมใหม่ | โจมตีเลย | หนีเร็ว | เก็บของ | สร้างบ้าน | ขุดดิน | ปลูกต้นไม้ | ใช้ไอเทม | บันทึกเกม
การบ้านเสร็จหรือยัง | อ่านหนังสือสอบ | ครูให้ทำอะไร | แปลว่าอะไร | เขียนยังไง | สะกดยังไง | ถามหน่อย | ใครเป็นนายก | เมืองหลวงของญี่ปุ่นคืออะไร | โลกกลมไหม | ทำไมฟ้าเป็นสีฟ้า | เล่านิทานให้ฟัง | เธอชื่ออะไร | เธอเป็นใคร | เธอทำอะไรได้บ้าง
ราคาเท่าไหร่ | แพงจัง | ลดหน่อยได้ไหม | มีสีอื่นไหม | ลองได้ไหม | ใส่ไม่ได้ | หลวมไป | คับไป | ของหมด | ส่งฟรีไหม | จ่ายเงินสด | ขอใบเสร็จ | คืนของได้ไหม | สแกนตรงนี้
ฝนตกหนักมาก | ฟ้าร้อง | แดดแรง | น้ำท่วมหรือเปล่า | อากาศดีจัง | หมอกลงจัด | ลมพัดแรง | ข้างนอกร้อนไหม | หน้าหนาวไปเหนือกัน | ฝุ่นเยอะมาก | พระอาทิตย์ตกแล้ว | หิมะตกไหม
ล้างรถวันไหน | เช็คลมยางหรือยัง | น้ำมันจะหมด | แบตใกล้หมด | ชาร์จมือถือให้ที | สายชาร์จอยู่ไหน | กุญแจรถอยู่ไหน | รถเสียงดังแปลกๆ | ยางแบน | ประกันหมดหรือยัง | ต่อทะเบียน | ถึงระยะเช็คแล้ว
ผ้าม่านที่บ้านเก่าแล้ว | หน้าต่างบ้านแตก | พัดลมที่บ้านพัง | แอร์ที่ห้องเสีย | ช่างแอร์จะมาพรุ่งนี้ | หลังคาบ้านสีแดง | กระจกแตก | กระจกเงาในห้องน้ำ | เบาะโซฟาเปื้อน | ลมหายใจ | ใจเย็นลงหน่อย | เย็นนี้ว่างไหม | ร้อนเงิน | หนาวใจ | เพลงชาติ | นักร้องคนนี้ตายแล้ว
ก | เอ๊ะ | โอ๊ย | อ้าว | ฮัลโหล | เฮ้ย | นี่ | นั่นไง | อันนี้ | ตรงนั้น | เขา | พี่ครับ | น้อง | หนู | ว้าว | ฮ่าๆ | จ๊ะเอ๋ | เย้ | อ๋อ | อืมๆ
""",
    "en": """
are we there yet | how much longer | which way now | turn right here | go straight | make a U-turn | keep left | slow down a bit | don't drive so fast | the light is green | there's a cop ahead | park over there | back it up slowly
step forward | step back | walk to the right | go left | turn around | sit down | stand up | come here | move over | jump | run | look behind you
are you hungry | what should we eat | I want pizza | this place is great | no onions please | can I have the bill | do you take cards | to go please | I'm full | iced latte with oat milk | hot soup would be nice | extra ice
close the door behind you | close your eyes | close the laptop | did you close the shop | the road is closed | close the app | turn off the lights at home | turn off your phone | shut the fridge | open the box | open your book | open a new tab | open the front door | the shop opens late | open the camera | open the map
add it to my cart | add more sugar | add him to the group | raise your hand | raise my salary | lower your expectations | reduce the price | increase the budget | bring it up tomorrow | put it down | pick it up | move the meeting | set the table | change the subject | switch seats with me
mom is calling | is dad home | the baby is sleeping | who was that | tell him I'm busy | I'll call you back | she didn't answer | my boss is angry | he's not coming | say hi to her
I'm tired | my head hurts | my back hurts | I have a cold | that's funny | that's so cute | I'm bored | well done | congratulations | I'm sorry | really | no way | yes | no | okay | sure | not now | wait a second | what did you say | forget it | good night | good morning | bye
is tomorrow a holiday | I have an exam on Monday | let's go to the beach | did you book the hotel | I lost my passport | the bag is in the trunk | who won | which team is better | that movie was bad | who's in it | your turn | start a new game | attack | use the item
what does it mean | how do you spell that | who is the president | why is the sky blue | who are you | what can you do | how much is it | too expensive | do you have it in blue | it doesn't fit | sold out | can I get a receipt
it's raining hard | nice weather today | the wind is strong outside | is it hot outside | it's snowing | the sun is setting | when did you wash the car | the tire is flat | where are the keys | charge my phone | where's the cable
the window at home is broken | the fan at home is broken | the AC guy is coming tomorrow | I'm a huge fan | he's so cool | cool story | hot topic | the roof needs paint | the curtains are old | play with the dog | he plays football | pause for thought | next week maybe | see you next time | previous owner
hey | oh | ouch | hmm | wow | huh | uh | this one | over there | that
""",
}

CASUAL = {
    "climate/mode|on": ("แอร์ไม่ทำงานเหรอ เปิดที | ในรถอบอ้าว เปิดแอร์ก่อนเถอะ | ขึ้นรถแล้วเปิดแอร์เลย | แอร์ติดหรือยัง ถ้ายังก็เปิดเลย | อยากได้แอร์แล้ว | สตาร์ทแอร์รอไว้เลย",
                        "get the AC going | let's have the AC on | we need some air conditioning in here | AC on before we melt | start up the air con, will you | the AC isn't on, switch it on"),
    "climate/mode|off": ("แอร์ไม่ต้องแล้ว ปิดเถอะ | ไม่ต้องใช้แอร์แล้ว | ดับแอร์เลย จะลงรถแล้ว | พอแล้วแอร์ ปิดได้ | แอร์ปิดไปเลยดีกว่า | ดับแอร์ก่อน เปลืองน้ำมัน",
                         "we don't need the AC anymore | that's enough AC, shut it off | no more air conditioning | cut the AC, we're getting out | AC off, save some fuel | I'd rather have the AC off"),
    "climate/mode|auto": ("แอร์ให้มันปรับเองเลย | ปล่อยแอร์ทำงานอัตโนมัติไป | แอร์ออโต้ดีกว่า ขี้เกียจปรับ | ให้รถคุมแอร์เอง", "let the AC run itself | leave the climate on auto | the car can manage the AC by itself | just use auto for the air con"),
    "climate/temperature|cooler": ("เหงื่อออกหมดแล้ว ทำให้เย็นหน่อย | ร้อนตับแตกเลย | ร้อนจะตายอยู่แล้ว | ในรถร้อนเหมือนซาวน่า | แอร์ไม่ค่อยเย็นเลย | ยังร้อนอยู่เลย | อยากให้เย็นกว่านี้อีก | ร้อนอ่ะ ทำไรหน่อย",
                                   "I'm sweating back here | it's boiling in this car | I'm melting | it's like a sauna in here | still too warm for me | this car is roasting | could be a bit cooler in here | the AC isn't cold enough"),
    "climate/temperature|warmer": ("หนาวจนตัวสั่นแล้ว | มือเย็นหมดแล้ว แอร์หนาวไป | ในรถหนาวอย่างกับขั้วโลก | หนาวไปแล้วนะ | แอร์เย็นเจี๊ยบเลย หนาว | ลูกหนาวแล้ว ปรับแอร์ให้อุ่นหน่อย | อยากให้อุ่นกว่านี้",
                                   "I'm freezing back here | my hands are like ice | it's like a fridge in this car | too cold for the kids | I'm shivering | brr, warm it up | it's getting a bit cold in here | could be a bit warmer in here"),
    "climate/fan_mode|up": ("ลมแอร์อ่อนไป | ลมแทบไม่ออกเลย แรงกว่านี้หน่อย | แอร์เป่าเบามาก เร่งหน่อย | อยากได้ลมแรงกว่านี้ | พัดลมแอร์แรงอีก", "I can barely feel the fan | more air from the vents | the fan is too weak | blow harder please, fan | need a stronger breeze from the AC"),
    "climate/fan_mode|down": ("ลมแอร์เป่าหน้าแรงไป | พัดลมแอร์ดังไป เบาหน่อย | ลมแรงจนผมปลิวแล้ว เบาพัดลมที | ลมแอร์เบากว่านี้ได้ไหม | แอร์เป่าแรงเกิน ลดพัดลม", "the fan is blowing too hard | that fan is loud, turn it down | too much air from the vents | a gentler fan please | the AC fan is making a racket, slow it down"),
    "media|play": ("อยากฟังเพลงจัง | เงียบเกินไป เปิดเพลงหน่อย | หาเพลงมาฟังหน่อย | ขอเพลงเพราะๆ สักเพลง | เปิดอะไรมาฟังแก้ง่วงหน่อย | เพลงมา | รถเงียบจัง เปิดเพลงดีกว่า | เล่นเพลงต่อได้แล้ว",
                   "let's hear some music | it's too quiet, put some music on | I feel like listening to music | how about some tunes | music would help me stay awake | give me a good song | get the music going again | a bit of music please"),
    "media|pause": ("เพลงพอก่อน จะคุยโทรศัพท์ | หยุดเพลงแป๊บ มีคนโทรมา | เพลงหยุดก่อน ขอคุยหน่อย | เบรกเพลงไว้ก่อน", "hold the music, I'm getting a call | stop the song for a second | music off for a moment, I need to talk | pause that, someone's calling"),
    "media|next": ("ไม่ชอบเพลงนี้ เปลี่ยนเลย | เพลงนี้เบื่อแล้ว ข้ามไป | เอาเพลงอื่นดีกว่า | เพลงนี้ไม่เพราะ ผ่าน | ขอเพลงใหม่ เพลงนี้ฟังบ่อยแล้ว | เปลี่ยนเพลงเถอะ", "I don't like this one, skip it | not this song, next | I'm sick of this song, change it | something else please, skip | anything but this song | change the song"),
    "media|previous": ("เมื่อกี้เพลงเพราะ ย้อนกลับไป | เอาเพลงเมื่อกี้อีกที | ข้ามเกิน กลับไปเพลงก่อน | เพลงที่แล้วดีกว่า กลับไปหน่อย", "I liked the last one, go back | oops, back to the song before | the one before was better, go back | take me back one song"),
    "media|volume_up": ("ฟังไม่ค่อยถนัด ดังอีกหน่อย | เสียงเบาจัง | ดังได้อีก | ขอดังอีกหน่อยนึง | แทบไม่ได้ยินเพลงเลย | เพลงมันๆ เร่งเสียงเลย | อยากให้ดังกว่านี้ | เสียงค่อยไป", "I can hardly hear the music | louder, I love this song | the music is too quiet | crank it up | a little more volume | make it louder than that | pump up the sound"),
    "media|volume_down": ("เพลงดังจนคุยไม่รู้เรื่อง | หนวกหู เบาเพลงหน่อย | เบากว่านี้ได้ไหม เพลงอะ | เพลงดังไป ลูกหลับอยู่ | ค่อยกว่านี้หน่อย เสียงเพลง | เสียงดังเกิน ปวดหู", "the music is hurting my ears | we can't talk over this music, lower it | bring the music down a little | the song is way too loud | not so loud, the kids are asleep, lower the music"),
    "media|mute": ("ขอเงียบสนิทเลย ปิดเสียง | ไม่เอาเสียงเลย | ตัดเสียงไปก่อน | เสียงปิดไปเลย", "kill the sound | no sound at all please | silence the speakers | cut the audio"),
    "windows_all|OPEN": ("อยากรับลมข้างนอก เปิดกระจกหน่อย | มีกลิ่นในรถ เปิดหน้าต่างที | กระจกลงหน่อย จะจ่ายค่าที่จอด | เอากระจกลง อยากสูดอากาศ", "I want some fresh air, windows down | it smells in here, open the windows | window down, I need to pay for parking | let some air in, open the windows"),
    "windows_all|CLOSE": ("ฝนสาดแล้ว ปิดกระจกเร็ว | ฝุ่นเข้า ปิดหน้าต่างที | เสียงลมดัง เอากระจกขึ้นหน่อย | ยังไม่ได้ปิดกระจกเลย ปิดด้วย", "rain is coming in, windows up | too much dust, close the windows | it's noisy outside, windows up please | the windows are still open, shut them"),
    "sunroof|OPEN": ("อยากเห็นดาว เปิดซันรูฟหน่อย | อากาศดี เปิดหลังคาดีกว่า | เปิดซันรูฟรับลมกัน", "let's see the stars, open the sunroof | nice day, sunroof open | sunroof open, I want some air"),
    "sunroof|CLOSE": ("ฝนลงแล้ว ซันรูฟปิดด่วน | ซันรูฟปิดเถอะ ฝุ่นเข้า | ลมเข้าเยอะ ปิดหลังคาดีกว่า | หลังคายังเปิดอยู่ ปิดให้ที", "it's raining, shut the sunroof quick | sunroof closed please, too windy | too much wind, close the roof | the sunroof is still open, close it"),
    "sunroof|STOP": ("ซันรูฟแค่นี้พอ | หลังคาเปิดเท่านี้พอแล้ว | ซันรูฟพอ หยุดตรงนี้", "that's enough sunroof, stop | sunroof, that's far enough | leave the sunroof right there"),
    "sunshade|OPEN": ("อยากได้แสง เปิดม่านหลังคา | ม่านไม่ต้องแล้ว เลื่อนออกเลย | มืดไป เปิดม่านบังแดดหน่อย", "let some light in, open the shade | too dark, sunshade open | we don't need the shade, slide it back"),
    "sunshade|CLOSE": ("แดดเข้าตา ปิดม่านหน่อย | แดดส่องหัวร้อนมาก เลื่อนม่านมาบัง | แดดแรง ม่านบังแดดปิดเลย", "the sun is in my eyes, close the shade | too sunny, shade closed | sun's on my head, pull the shade over"),
    "sunshade|STOP": ("ม่านเท่านี้พอ | ม่านแค่ครึ่งเดียวพอ หยุด | ม่านหลังคาพอแล้ว หยุดตรงนั้น", "that's enough shade, stop there | shade, that's far enough | leave the shade halfway, stop"),
    "tailgate|OPEN": ("ของเต็มมือ เปิดท้ายให้หน่อย | จะเอากระเป๋าขึ้นรถ เปิดฝาท้ายที | ขนของขึ้นรถ เปิดท้ายเลย | ท้ายรถเปิดหน่อย จะหยิบของ", "my hands are full, open the trunk | I've got bags to load, trunk open | need to get my stuff, open the tailgate | open the boot for the luggage"),
    "tailgate|CLOSE": ("ขนของเสร็จแล้ว ปิดท้ายเลย | ของขึ้นหมดแล้ว ฝาท้ายปิดได้ | ลืมปิดท้ายรถ ปิดให้ที", "all loaded, close the trunk | bags are in, shut the tailgate | I left the boot open, close it"),
    "tailgate|STOP": ("ฝาท้ายจะชนเพดาน หยุดก่อน | ท้ายรถแค่นี้พอ หยุด | ท้ายพอแล้ว เดี๋ยวชน", "the trunk will hit the ceiling, stop it | tailgate, that's high enough, stop | that's enough, hold the trunk there"),
    "seat_vent_driver|off": ("หลังเย็นไปแล้ว ปิดลมเบาะคนขับ | พัดลมเบาะฉันพอแล้ว ปิด", "my back is cold, driver seat fan off | that's enough seat cooling for the driver, turn it off"),
    "seat_vent_driver|high": ("หลังเปียกหมดแล้ว เปิดลมเบาะคนขับแรงๆ | เบาะคนขับร้อนมาก เปิดพัดลมเบาะแรงสุด", "my back is soaked, driver seat fan on high | the driver's seat is hot, max seat cooling"),
    "seat_vent_driver|low": ("ลมเบาะคนขับเบาๆ พอ | เปิดพัดลมเบาะฉันนิดเดียวพอ เบาๆ", "just a little seat cooling for the driver, low | driver seat fan, gently"),
    "seat_vent_passenger|off": ("คนข้างๆ หนาวหลังแล้ว ปิดลมเบาะผู้โดยสาร | ลมเบาะผู้โดยสารไม่ต้องแล้ว | เบาะเย็นคนนั่งข้างปิดได้แล้ว", "she's cold, passenger seat fan off | no more seat cooling for the passenger"),
    "seat_vent_passenger|high": ("แฟนร้อนหลัง เปิดลมเบาะผู้โดยสารแรงๆ | เบาะผู้โดยสารเอาลมแรงสุดเลย", "my wife is hot, passenger seat cooling on high | give the passenger seat the strongest fan"),
    "seat_vent_passenger|low": ("ลมเบาะผู้โดยสารเบาๆ ก็พอ | เปิดพัดลมเบาะข้างคนขับนิดหน่อย เบาๆ", "a gentle fan for the passenger seat, low | passenger seat cooling, just a little"),
    "wireless_charging|on": ("มือถือแบตจะหมด เปิดที่ชาร์จไร้สายที | วางมือถือบนแท่นแล้ว เปิดชาร์จเลย | แท่นชาร์จไม่ทำงาน เปิดหน่อย", "my phone is dying, turn on the wireless charger | phone's on the pad, start charging | the charging pad isn't on, switch it on"),
    "wireless_charging|off": ("มือถือร้อนมาก ปิดแท่นชาร์จ | ชาร์จเต็มแล้ว ปิดที่ชาร์จไร้สาย | ไม่ต้องชาร์จแล้ว ปิดแท่น", "my phone is getting hot, charger off | it's fully charged, turn off the charging pad | no need to charge anymore, pad off"),
    "drl|on": ("ไฟกลางวันยังไม่ติด เปิดด้วย | ออกต่างจังหวัด เปิดไฟเดย์ไลท์ไว้", "the daytime lights aren't on, switch them on | highway ahead, daytime lights on"),
    "drl|off": ("ไฟเดย์ไลท์ไม่ต้องแล้ว ดับเลย | จอดนอนในรถ ปิดไฟกลางวันที", "no need for the daytime lights, off | we're parked, daytime lights off"),
    "open_app|carplay": ("อยากใช้คาร์เพลย์ | ขอหน้าจอคาร์เพลย์หน่อย", "I want CarPlay on the screen | switch over to CarPlay"),
    "open_app|android_auto": ("อยากใช้แอนดรอยด์ออโต้ | ขอหน้าจอแอนดรอยด์ออโต้หน่อย", "I want Android Auto on the screen | switch over to Android Auto"),
}

CASUAL_NUMBERS = {   # after so many numbers that mean nothing, a bare "make it 22" needs its own examples
    "climate/temperature|#": ((16, 30), "ปรับเป็น {n} | ตั้งไว้ที่ {n} | ตั้งเป็น {n} | เปลี่ยนเป็น {n} | เอา {n} พอ | ขอ {n} ก็พอ | {n} กำลังดี | {n} องศากำลังสบาย | ลดเหลือ {n} | เพิ่มเป็น {n} | ร้อนไป เอา {n} | หนาวไป เอา {n} | แอร์สัก {n} | แอร์แค่ {n} | อุณหภูมิ {n} | แอร์ไม่เย็น เอา {n}",
                              "set it to {n} | make it {n} | change it to {n} | put it on {n} | let's do {n} | {n} is fine | {n} should be good | go down to {n} | bring it up to {n} | AC on {n} | how about {n} degrees | I'd like {n} | too hot, {n} please | too cold, {n} please"),
    "climate/fan_mode|#": ((1, 7), "แอร์เบอร์ {n} | เอาลมสัก {n} | ลม {n} พอ | พัดลมแค่ {n} | แรงลมเบอร์ {n} | เปิดลมเบอร์ {n} | ลมแอร์เบอร์ {n} | ลดพัดลมเหลือ {n} | เพิ่มลมเป็น {n} | พัดลมแอร์สัก {n} | ลมแรงไป เอาเบอร์ {n} | ลมเบาไป เอาเบอร์ {n}",
                           "fan at {n} please | fan to {n} | give me fan speed {n} | drop the fan to {n} | bump the fan to {n} | {n} on the fan | airflow at {n} | blower on {n} | fan's too weak, make it {n} | fan's too loud, make it {n}"),
}

AROUND = {"th": (["", "", "พี่ ", "นี่ ", "เธอ ", "แม่ ", "เออ ", "แล้ว"], ["", "ครับ", "ค่ะ", "นะ", "นะครับ", "สิ", "ด้วย", "เลย", "แล้ว", "อะ"]),
          "en": (["", "", "hey ", "so ", "well, ", "mom, ", "I think "], ["", " please", " okay", " right", " you know", " now"])}


def split(text):
    return [s.strip() for s in text.replace("\n", "|").split("|") if s.strip()]


def number(rng, kind):
    if kind == "n":
        return rng.randint(1, 9)
    return rng.randint(10, 60) if kind == "t" else rng.choice((rng.randint(61, 200), rng.randint(201, 9999), 10 * rng.randint(7, 90)))


def casual_commands(forms=3, seed=0, per_number=5):
    """[(text, class)] from CASUAL: each once as written and forms - 1 times with a word around it; from CASUAL_NUMBERS
    each per_number times, every other one as written. Test and dev sentences are dropped. So is anything from CASUAL
    that holds a test sentence or sits inside one, and any number phrasing found in a test file with another number."""
    from gen_train_data import norm
    tests, rng, out, seen = test_sentences(), random.Random(seed), [], set()
    long = [t for t in tests if len(t) >= 8]
    for name, texts in CASUAL.items():
        for lang, text in zip(("th", "en"), texts):
            front, back = AROUND[lang]
            for s in split(text):
                if norm(s) in tests or any(t in norm(s) or norm(s) in t for t in long):
                    continue
                for i in range(forms):
                    t = s if i == 0 else rng.choice(front) + s + rng.choice(back)
                    if norm(t) not in seen and norm(t) not in tests:
                        seen.add(norm(t))
                        out.append((t, name))
    shapes = {re.sub(r"\d+", "#", t) for t in test_sentences("eval_*.tsv")}
    for name, (span, *texts) in CASUAL_NUMBERS.items():
        for lang, text in zip(("th", "en"), texts):
            front, back = AROUND[lang]
            for s in split(text):
                for i, n in enumerate(rng.sample(range(span[0], span[1] + 1), per_number)):
                    t = s.replace("{n}", str(n))
                    t = t if i % 2 == 0 else rng.choice(front) + t + rng.choice(back)
                    k = norm(t)
                    if k not in tests and k not in seen and re.sub(r"\d+", "#", k) not in shapes:
                        seen.add(k)
                        out.append((t, name))
    return out


def test_sentences(files="*_*.tsv"):
    from eval_laya import load_rows
    from gen_train_data import norm
    here = os.path.dirname(os.path.abspath(__file__))
    return {norm(r["text"]) for p in glob.glob(os.path.join(here, files)) for r in load_rows(p)}


def offtopic_commands(per_number=2, plain_forms=1, seed=0):
    """Sentences for `none`: each number template `per_number` times, each plain one `plain_forms` times."""
    from gen_train_data import norm
    tests = test_sentences()
    rng, out, seen = random.Random(seed), [], set()

    def add(text):
        k = norm(text)
        if k and k not in tests and k not in seen:
            seen.add(k)
            out.append(text)

    for lang in ("th", "en"):
        front, back = AROUND[lang]
        for s in split(NUMBERS[lang]):
            for i in range(per_number):
                t = s
                for kind in "ntb":
                    while "{%s}" % kind in t:
                        t = t.replace("{%s}" % kind, str(number(rng, kind)), 1)
                add(t if i % 2 == 0 else rng.choice(front) + t + rng.choice(back))
        for s in split(PLAIN[lang]):
            for i in range(plain_forms):
                add(s if i == 0 else rng.choice(front) + s + rng.choice(back))
    return out


if __name__ == "__main__":
    print("\n".join([f"{t}\tnone|-" for t in offtopic_commands()] + [f"{t}\t{c}" for t, c in casual_commands()]))
