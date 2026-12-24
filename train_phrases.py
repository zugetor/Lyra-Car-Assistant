"""
train_phrases.py  --  phrase bank for gen_train_data.py

Many ways to say the same command, per control and payload, in Thai and English.
{o} is replaced by every object word of the control (e.g. ฝาท้าย / ประตูหลัง / ท้ายรถ),
{n} by a number. gen_train_data.py adds politeness prefixes/suffixes on top.

To support a new way of saying something, add it here and re-run gen_train_data.py.
Keys are the real control keys (as in eval_commands.tsv), not the labels the model sees.
"""

# --------------------------------------------------------------------------- wrappers
TH_PREFIX = ["", "ช่วย", "ขอ", "รบกวน", "ช่วย", "ขอ"]          # only in front of a verb
TH_SUFFIX = ["", "หน่อย", "ด้วย", "ให้หน่อย", "ที", "ครับ", "ค่ะ", "นะ", "หน่อยครับ", "หน่อยค่ะ", "ให้หน่อยครับ", "เลย"]
EN_PREFIX = ["", "please ", "can you ", "could you ", "hey, ", "", ""]
EN_SUFFIX = ["", " please", " now", " for me", ""]
# Filler words some speech models put in front of a command ("ก็ เล่นเพลงต่อ"). gen_train_data.py puts one in front
# of a share of every class, so they never decide the answer.
TH_FILLER = ["ก็", "ก็ ", "แล้วก็", "แล้วก็ ", "เอ่อ ", "อืม ", "แล้ว", "ก็แล้ว", "ไลร่า ", "เฮ้ ไลร่า ", "นี่ ",
             "ไลร่า"]   # also a name in front, as with a wake word
EN_FILLER = ["um ", "uh ", "and ", "so ", "okay ", "um, ", "and then ", "Lyra, ", "hey Lyra, "]

# --------------------------------------------------------------------------- OPEN / CLOSE / STOP
# Each part has its own payload question (car_questions.json), because up and down flip between parts:
# ขึ้น / up opens the tailgate and the sunroof (tilted up) but closes a window; ลง / down is the reverse.
# "th_updown" / "en_updown" are those direction phrasings, sampled on their own (gen_train_data.py) so they always
# get their share. "th_one" / "en_one": one window on its own, which is windows_all until the car gets single-window
# controls (phase 2); it goes through the plain and the up/down templates, also sampled on its own.
MOTION = {
    "windows_all": {
        "th_obj": ["กระจก", "กระจกทุกบาน", "กระจกทั้งหมด", "หน้าต่าง", "หน้าต่างทุกบาน", "กระจกรถ", "กระจกหน้าต่าง",
                   "หน้าต่างรถ", "กระจกทั้งคัน"],
        "en_obj": ["the windows", "all windows", "all the windows", "every window", "the car windows", "windows",
                   "all four windows"],
        "th_one": ["กระจกคนขับ", "กระจกฝั่งคนขับ", "กระจกผู้โดยสาร", "กระจกฝั่งผู้โดยสาร", "กระจกหน้า", "กระจกหลัง",
                   "กระจกฝั่งขวา", "กระจกข้างคนขับ", "หน้าต่างคนขับ", "กระจกด้านหลัง"],
        "en_one": ["the driver window", "the driver's window", "my window", "the passenger window", "the front windows",
                   "the back windows", "the rear window", "the window", "the left window"],
        "th": {"OPEN": ["เปิด{o}", "ลด{o}ลง", "ลด{o}", "เปิด{o}ลง"],
               "CLOSE": ["ปิด{o}", "ขึ้น{o}", "ยก{o}ขึ้น", "ปิด{o}ให้สนิท"],
               "STOP": ["หยุด{o}", "หยุดเลื่อน{o}", "{o}หยุดก่อน", "พอแล้ว หยุด{o}"]},
        "en": {"OPEN": ["open {o}", "roll down {o}", "lower {o}", "put {o} down"],
               "CLOSE": ["close {o}", "shut {o}", "roll up {o}", "raise {o}", "put {o} up"],
               "STOP": ["stop {o}", "stop moving {o}", "hold {o} there", "freeze {o}"]},
        "th_updown": {"OPEN": ["เอา{o}ลง", "ปรับ{o}ลง", "เลื่อน{o}ลง", "{o}ลง", "ดึง{o}ลง", "ลด{o}ลงให้สุด", "เอา{o}ลงหมด"],
                      "CLOSE": ["เอา{o}ขึ้น", "ปรับ{o}ขึ้น", "เลื่อน{o}ขึ้น", "{o}ขึ้น", "ดัน{o}ขึ้น", "ยก{o}ขึ้นให้สุด",
                                "เอา{o}ขึ้นให้หมด"]},
        "en_updown": {"OPEN": ["{o} down", "roll {o} down", "bring {o} down", "drop {o}", "let {o} down",
                               "wind {o} down", "{o} all the way down"],
                      "CLOSE": ["{o} up", "roll {o} up", "bring {o} up", "wind {o} up", "{o} all the way up",
                                "put {o} back up"]},
    },
    "tailgate": {
        "th_obj": ["ฝาท้าย", "ประตูหลัง", "ท้าย", "ท้ายรถ", "ประตูท้าย", "ฝากระโปรงท้าย", "ฝาหลัง", "ประตูท้ายรถ",
                   "ที่เก็บของท้ายรถ", "กระโปรงหลัง"],
        "en_obj": ["the tailgate", "the trunk", "the boot", "the rear hatch", "the back door", "the liftgate",
                   "the hatch", "the trunk lid"],
        "th": {"OPEN": ["เปิด{o}", "ยก{o}ขึ้น", "เปิด{o}ขึ้น"],
               "CLOSE": ["ปิด{o}", "ปิด{o}ลง", "ปิด{o}ให้สนิท"],
               "STOP": ["หยุด{o}", "{o}หยุดก่อน", "หยุดเลื่อน{o}"]},
        "en": {"OPEN": ["open {o}", "pop {o}", "lift {o}", "open up {o}"],
               "CLOSE": ["close {o}", "shut {o}", "close {o} down"],
               "STOP": ["stop {o}", "stop moving {o}", "hold {o}"]},
        "th_updown": {"OPEN": ["เอา{o}ขึ้น", "ปรับ{o}ขึ้น", "เลื่อน{o}ขึ้น", "{o}ขึ้น", "ดัน{o}ขึ้น", "ยก{o}ขึ้นให้สุด"],
                      "CLOSE": ["เอา{o}ลง", "ปรับ{o}ลง", "เลื่อน{o}ลง", "{o}ลง", "ดัน{o}ลง", "ดึง{o}ลง", "กด{o}ลง"]},
        "en_updown": {"OPEN": ["{o} up", "raise {o}", "lift {o} up", "put {o} up", "bring {o} up", "swing {o} up"],
                      "CLOSE": ["{o} down", "lower {o}", "put {o} down", "bring {o} down", "pull {o} down",
                                "let {o} down", "swing {o} down"]},
    },
    "sunroof": {
        "th_obj": ["ซันรูฟ", "หลังคา", "หลังคากระจก", "หลังคาซันรูฟ", "กระจกหลังคา", "มูนรูฟ", "หลังคาแก้ว"],
        "en_obj": ["the sunroof", "the moonroof", "the roof", "the glass roof", "the panoramic roof", "sunroof"],
        "th": {"OPEN": ["เปิด{o}", "เลื่อน{o}เปิด", "แง้ม{o}"],
               "CLOSE": ["ปิด{o}", "เลื่อน{o}ปิด"],
               "STOP": ["หยุด{o}", "{o}หยุดก่อน", "หยุดเลื่อน{o}"]},
        "en": {"OPEN": ["open {o}", "slide {o} open", "tilt {o} open"],
               "CLOSE": ["close {o}", "shut {o}", "slide {o} closed"],
               "STOP": ["stop {o}", "stop moving {o}", "hold {o} there"]},
        "th_updown": {"OPEN": ["ยก{o}ขึ้น", "แง้ม{o}ขึ้น", "เปิด{o}ขึ้น", "เลื่อน{o}ไปข้างหลัง"],
                      "CLOSE": ["เอา{o}ลง", "ปิด{o}ลง", "ลด{o}ลง", "เลื่อน{o}มาข้างหน้า"]},
        "en_updown": {"OPEN": ["tilt {o} up", "pop {o} up", "slide {o} back", "push {o} back", "vent {o}"],
                      "CLOSE": ["put {o} down", "bring {o} down", "slide {o} forward", "tilt {o} down"]},
    },
    "sunshade": {
        "th_obj": ["ม่านหลังคา", "ม่านบังแดด", "ม่านซันรูฟ", "ม่านบังแดดหลังคา", "ที่บังแดดหลังคา", "ม่าน",
                   "ม่านกันแดด", "ม่านใต้ซันรูฟ"],
        "en_obj": ["the sunshade", "the sun shade", "the roof shade", "the roof blind", "the sunroof shade",
                   "the shade", "the sun blind"],
        "th": {"OPEN": ["เปิด{o}", "เลื่อน{o}ออก", "เก็บ{o}"],
               "CLOSE": ["ปิด{o}", "ดึง{o}ปิด", "กาง{o}"],
               "STOP": ["หยุด{o}", "{o}หยุดก่อน", "หยุดเลื่อน{o}"]},
        "en": {"OPEN": ["open {o}", "pull back {o}", "retract {o}"],
               "CLOSE": ["close {o}", "draw {o}", "pull {o} closed"],
               "STOP": ["stop {o}", "stop moving {o}", "hold {o}"]},
        "th_updown": {"OPEN": ["ดึง{o}กลับ", "เลื่อน{o}กลับ", "เลื่อน{o}ไปข้างหลัง", "เก็บ{o}เข้าไป"],
                      "CLOSE": ["ดึง{o}มาปิด", "เลื่อน{o}มาปิด", "เลื่อน{o}มาข้างหน้า", "ดึง{o}ออกมา"]},
        "en_updown": {"OPEN": ["roll {o} back", "slide {o} back", "push {o} back", "open up {o}"],
                      "CLOSE": ["pull {o} across", "pull {o} over", "slide {o} forward", "draw {o} over",
                                "roll {o} out"]},
    },
}

# --------------------------------------------------------------------------- climate
AIRCON = {  # climate/mode: on (as it was) / auto (auto mode) / off
    "th": {"on": ["เปิดแอร์", "เปิดเครื่องปรับอากาศ", "เปิดระบบปรับอากาศ", "ร้อนจัง เปิดแอร์", "เปิดแอร์ที",
                  "เปิดแอร์รถ", "สตาร์ทแอร์", "เปิดแอร์ก่อน", "เปิดแอร์ได้เลย", "ขอแอร์",
                  "เปิดเครื่องปรับอากาศในรถ", "แอร์เปิด"],
           "auto": ["แอร์ออโต้", "ตั้งแอร์เป็นออโต้", "เปิดแอร์อัตโนมัติ", "เปิดแอร์แบบออโต้", "ตั้งแอร์อัตโนมัติ",
                    "ปรับแอร์เป็นออโต้", "แอร์โหมดอัตโนมัติ", "เปลี่ยนแอร์เป็นออโต้", "ตั้งโหมดแอร์อัตโนมัติ",
                    "เปิดโหมดออโต้ของแอร์", "ใช้แอร์ออโต้", "ปรับเป็นโหมดออโต้", "แอร์ระบบอัตโนมัติ",
                    "ตั้งเครื่องปรับอากาศเป็นอัตโนมัติ"],
           "off": ["ปิดแอร์", "ปิดเครื่องปรับอากาศ", "ปิดระบบปรับอากาศ", "ไม่เอาแอร์แล้ว", "ปิดแอร์ก่อน",
                   "หยุดแอร์", "ปิดแอร์รถ", "เลิกเปิดแอร์"]},
    "en": {"on": ["turn on the AC", "turn on the air conditioning", "AC on", "start the air con", "switch on the AC",
                  "turn the aircon on", "turn on the climate", "climate on", "switch the air conditioner on",
                  "put the AC on", "get the AC on", "air con on", "start the air conditioning", "I need the AC"],
           "auto": ["set the AC to auto", "auto climate", "put the AC on auto", "AC on auto", "auto mode on the air con",
                    "turn on auto mode for the AC", "automatic climate control", "switch the AC to automatic",
                    "set the climate to automatic", "AC to auto mode", "make the AC automatic",
                    "change the air conditioning to auto", "climate auto mode", "let the AC run on auto",
                    "turn on auto climate", "switch on the automatic AC", "turn the AC on in auto mode"],
           "off": ["turn off the AC", "AC off", "switch off the air conditioning", "kill the AC", "stop the air con",
                   "shut off the climate", "turn the aircon off", "climate off", "switch the AC off"]},
}

TEMP_NUMBER = {  # climate/temperature with a number (the number is read by rule)
    "th": ["ตั้งอุณหภูมิ {n} องศา", "แอร์ {n} องศา", "ปรับแอร์เป็น {n}", "ขอ {n} องศา", "อุณหภูมิ {n}",
           "ตั้งแอร์ {n} องศา", "เอา {n} องศา", "ปรับอุณหภูมิเป็น {n} องศา", "เปิดแอร์ {n} องศา",
           "ตั้งแอร์ที่ {n}", "{n} องศา", "ปรับเป็น {n} องศา", "ปรับอุณหภูมิ {n}"],
    "en": ["set the temperature to {n}", "{n} degrees", "make it {n} degrees", "set the AC to {n}",
           "temperature {n}", "change the temperature to {n} degrees", "I want {n} degrees",
           "turn on the AC to {n} degrees", "set it to {n} degrees", "temperature to {n} degrees Celsius",
           "{n} degrees Celsius", "adjust the temperature to {n}"],
    "numbers": list(range(17, 34)),
}

TEMP_DIR = {  # climate/temperature without a number: warmer / cooler
    "th": {"warmer": ["ฉันหนาว", "หนาว", "หนาวจัง", "หนาวมาก", "เย็นไป", "แอร์เย็นไป", "เพิ่มอุณหภูมิ",
                      "ปรับให้อุ่นขึ้น", "อุ่นขึ้นอีก", "ลดความเย็น", "ลดแอร์ลง หนาวแล้ว", "ขึ้นอุณหภูมิ",
                      "หนาวสั่นเลย", "แอร์เย็นเกินไป", "ปรับอุณหภูมิขึ้น", "ขออุ่นกว่านี้"],
           "cooler": ["ร้อน", "ร้อนจัง", "ฉันร้อน", "ร้อนมาก", "ลดอุณหภูมิ", "ลดอุณหภูมิลง", "เย็นกว่านี้",
                      "ขอเย็นๆ", "ทำให้เย็นลง", "เพิ่มความเย็น", "แอร์ไม่เย็นเลย", "ร้อนเหงื่อแตก",
                      "ปรับอุณหภูมิลง", "เย็นอีกนิด", "ร้อนอบอ้าว"]},
    "en": {"warmer": ["I'm cold", "it's cold", "it's freezing in here", "make it warmer", "warmer", "turn up the heat",
                      "raise the temperature", "a bit warmer", "turn the temperature up", "it's too cold",
                      "I'm freezing", "warm it up", "too much AC", "increase the temperature"],
           "cooler": ["I'm hot", "it's too hot", "make it cooler", "cooler", "lower the temperature",
                      "turn the temperature down", "cool it down", "it's boiling in here", "a bit cooler",
                      "it's hot in here", "I'm sweating", "decrease the temperature", "colder"]},
}

FAN_NUMBER = {  # climate/fan_mode with a number
    "th": ["พัดลมระดับ {n}", "ปรับลมเป็น {n}", "ความแรงลม {n}", "ลมแอร์ระดับ {n}", "ตั้งพัดลม {n}",
           "ปรับพัดลมเป็นระดับ {n}", "ลมระดับ {n}", "เปิดพัดลมเบอร์ {n}", "แรงลมเบอร์ {n}"],
    "en": ["fan speed {n}", "set the fan to {n}", "fan level {n}", "blower to {n}", "set the fan speed to level {n}",
           "fan to level {n}", "change the fan to {n}", "put the fan on {n}", "turn the fan up to {n}",
           "turn the fan down to {n}", "blower speed {n}", "set the blower to {n}", "air flow to {n}",
           "the AC fan on {n}"],
    "numbers": list(range(1, 8)),
}

FAN_DIR = {  # climate/fan_mode without a number: up / down
    "th": {"up": ["เพิ่มลม", "แรงลมขึ้น", "เร่งพัดลม", "ลมแรงขึ้น", "เปิดลมแรงๆ", "ลมเบาไป", "เพิ่มพัดลม",
                  "เร่งลมแอร์", "ลมไม่ค่อยมา", "เพิ่มแรงลม"],
           "down": ["ลดลม", "ลมเบาลง", "ลดพัดลม", "ลมแรงไป", "เบาลม", "ลดแรงลม", "ลมแอร์แรงเกินไป", "ลดลมแอร์"]},
    "en": {"up": ["more air", "fan up", "turn up the fan", "increase the fan", "stronger fan", "more fan",
                  "blow more air", "speed up the fan", "fan higher"],
           "down": ["less air", "fan down", "turn down the fan", "decrease the fan", "weaker fan", "too much air",
                    "slow the fan down", "fan lower", "less fan"]},
}

# --------------------------------------------------------------------------- seats
SEAT_VENT = {  # seat_vent_driver / seat_vent_passenger: off / low / high (the car has two levels: medium is low)
    "seats": {"seat_vent_driver": {"th": ["เบาะคนขับ", "เบาะฝั่งคนขับ", "เบาะผม", "เบาะฉัน", "ที่นั่งคนขับ"],
                                   "en": ["driver seat", "driver's seat", "driver side seat"]},
              "seat_vent_passenger": {"th": ["เบาะผู้โดยสาร", "เบาะฝั่งผู้โดยสาร", "เบาะข้างคนขับ", "ที่นั่งผู้โดยสาร",
                                             "เบาะซ้าย"],
                                      "en": ["passenger seat", "front passenger seat", "passenger side seat",
                                             "co-driver seat"]}},
    "vent": {"th": ["ระบายอากาศ", "พัดลม", "ลมเย็น", "ช่องลม", "ระบบระบายอากาศ"],   # seats already say เบาะ
             "en": ["ventilation", "cooling", "seat fan", "ventilated seat", "seat cooling"]},
    # "level 2" is left out: it was medium, but in a car with two levels it can mean the higher one.
    "levels": {"th": {"low": ["ระดับต่ำ", "เบาๆ", "ระดับ 1", "ต่ำ", "ระดับกลาง", "ปานกลาง", "กลาง", "กลางๆ"],
                      "high": ["ระดับสูง", "แรงสุด", "ระดับ 3", "สูงสุด", "แรงๆ"]},
               "en": {"low": ["low", "on low", "level one", "to low", "medium", "on medium", "to medium"],
                      "high": ["high", "on high", "level three", "to max", "to high"]}},
    "th": {"on": ["เปิด{v}{s}{l}", "เปิด{v}{s} {l}", "{v}{s}{l}", "ตั้ง{v}{s}{l}", "ปรับ{v}{s}เป็น{l}"],
           "off": ["ปิด{v}{s}", "ปิด{v}ของ{s}", "ไม่เอา{v}{s}แล้ว"]},
    "en": {"on": ["turn on the {s} {v} {l}", "set the {s} {v} {l}", "{s} {v} {l}", "switch the {s} {v} {l}",
                  "put the {s} {v} {l}"],
           "off": ["turn off the {s} {v}", "switch off the {s} {v}", "{s} {v} off", "stop the {s} {v}"]},
}

# --------------------------------------------------------------------------- on / off switches
SWITCH = {
    "drl": {"th_obj": ["ไฟเดย์ไลท์", "ไฟวิ่งกลางวัน", "ไฟกลางวัน", "เดย์ไลท์", "ไฟ DRL", "ไฟเดย์ไลท์รถ"],
            "en_obj": ["the daytime running lights", "the DRL", "the DRLs", "daytime lights", "the day lights",
                       "daytime running lights"]},
    "wireless_charging": {"th_obj": ["ที่ชาร์จไร้สาย", "ชาร์จไร้สาย", "แท่นชาร์จไร้สาย", "ที่ชาร์จมือถือไร้สาย",
                                     "ชาร์จมือถือแบบไร้สาย", "แท่นชาร์จมือถือ", "ที่ชาร์จโทรศัพท์"],
                          "en_obj": ["wireless charging", "the wireless charger", "the phone charger",
                                     "the charging pad", "wireless phone charging", "the phone charging pad"]},
}
SWITCH_VERBS = {"th": {"on": ["เปิด{o}", "เปิดใช้{o}", "ใช้{o}"], "off": ["ปิด{o}", "ปิดใช้{o}", "ไม่ใช้{o}", "หยุด{o}"]},
                "en": {"on": ["turn on {o}", "switch on {o}", "enable {o}", "{o} on", "activate {o}"],
                       "off": ["turn off {o}", "switch off {o}", "disable {o}", "{o} off", "deactivate {o}"]}}

# --------------------------------------------------------------------------- media
MEDIA = {
    "th": {"play": ["เปิดเพลง", "เล่นเพลง", "เล่นต่อ", "เล่นเพลงต่อ", "ขอฟังเพลง", "เปิดเพลงฟัง", "อยากฟังเพลง",
                    "เปิดเพลงต่อ", "เล่น", "เปิดเพลงที่ฟังค้างไว้", "เปิดเพลงอะไรก็ได้", "ขอเพลงอะไรก็ได้สักเพลง",
                    "อยากฟังเพลงอะไรก็ได้", "เปิดเพลงให้ฟังยาวๆ", "เปิดเพลงฟังสักชั่วโมง", "ขอเพลงฟังระหว่างขับรถ"],
           "pause": ["หยุดเพลง", "พักเพลง", "หยุดเล่น", "ปิดเพลง", "หยุดเพลงก่อน", "พอก่อน หยุดเพลง", "หยุดชั่วคราว",
                     "พักเพลงไว้ก่อน"],
           "next": ["เพลงถัดไป", "ข้ามเพลง", "เปลี่ยนเพลง", "เพลงต่อไป", "ข้ามเพลงนี้", "ไปเพลงต่อไป", "ไม่ชอบเพลงนี้ ข้าม",
                    "เพลงหน้า"],
           "previous": ["เพลงก่อนหน้า", "ย้อนเพลง", "ย้อนกลับเพลง", "กลับไปเพลงก่อน", "ย้อนไปเพลงเมื่อกี้",
                        "เอาเพลงเมื่อกี้", "เปิดเพลงที่แล้ว", "ขอเพลงที่แล้ว", "ย้อนกลับไปเพลงที่แล้ว", "เพลงเมื่อกี้",
                        "เล่นเพลงเมื่อกี้", "ขอเพลงก่อนหน้า", "กลับไปเพลงเมื่อกี้", "เปิดเพลงก่อนหน้าให้หน่อย",
                        "ถอยไปเพลงที่แล้ว", "เอาเพลงที่แล้วกลับมา"],
           "volume_up": ["เพิ่มเสียง", "เสียงดังขึ้น", "เร่งเสียง", "ดังขึ้นหน่อย", "เพิ่มเสียงเพลง", "เสียงเบาไป",
                         "เปิดเสียงดังๆ", "เร่งเสียงเพลง", "ไม่ค่อยได้ยิน เพิ่มเสียง"],
           "volume_down": ["ลดเสียง", "เบาเสียง", "เสียงเบาลง", "ลดเสียงลง", "เบาลงหน่อย", "เสียงดังไป", "ลดเสียงเพลง",
                           "เบาเพลงลง"],
           "mute": ["ปิดเสียง", "ปิดเสียงเพลง", "เงียบ", "ปิดเสียงหมด", "ขอเงียบๆ", "ปิดเสียงทั้งหมด"]},
    "en": {"play": ["play music", "play some music", "resume", "resume the music", "play", "start the music",
                    "put some music on", "continue the song", "play my playlist", "unpause"],
           "pause": ["pause", "pause the music", "stop the music", "stop playing", "hold the music", "pause the song",
                     "stop the song"],
           "next": ["next song", "next track", "skip", "skip this track", "play the next one", "skip this song",
                    "next", "change the song"],
           "previous": ["previous song", "previous track", "go back a song", "last song", "play the previous one",
                        "back one song", "replay the last song", "go to the last song", "skip back",
                        "go back to the previous track", "back a track", "the song before this one",
                        "play the song before", "go back to the last song"],
           "volume_up": ["volume up", "louder", "turn it up", "turn up the volume", "increase the volume",
                         "make it louder", "raise the volume", "I can't hear it"],
           "volume_down": ["volume down", "quieter", "turn it down", "turn down the volume", "lower the volume",
                           "too loud", "decrease the volume", "make it quieter"],
           "mute": ["mute", "mute the audio", "mute the sound", "silence", "mute the music", "mute everything"]},
}

# Asking for a song, an artist, a genre or a playlist by name is media = play, whatever the name says: names that
# sound like a control (แอร์, ลม, หนาว, ไฟ, Cold, Windows, Stop, Next) must not pull the answer elsewhere.
# Sampled on their own (gen_train_data.py). Invented or generic names: the Gowajee test set's names stay out.
MEDIA_NAMES = {
    "th": {"templates": ["ขอเพลง {x}", "เปิดเพลง {x}", "เล่นเพลง {x}", "เล่นเพลงของ {x}", "ขอฟังเพลง {x}",
                         "เปิดเพลงของ {x}", "อยากฟังเพลง {x}", "ขอเพลงของ {x}", "เปิดเพลง{x}", "ขอเพลง{x}ให้ฟังหน่อย",
                         "เล่นเพลงจากเพลย์ลิสต์ {x}", "เปิดเพลย์ลิสต์ {x}", "เปิดเพลงในเพลย์ลิสต์ {x}", "ขอฟัง {x}",
                         "เปิด {x} ให้ฟังหน่อย"],
           "names": ["คาราบาว", "พงษ์สิทธิ์", "ปาล์มมี่", "ค็อกเทล", "มาลีฮวนน่า", "พาราด็อกซ์", "ไผ่ พงศธร",
                     "ลิปตา", "สิงโต นำโชค", "แอร์ไลน์", "แอร์ ธิดา", "ลมหายใจ", "ลมร้อน", "หนาวนี้ไม่มีเธอ",
                     "ร้อนรัก", "ฝนตกที่หน้าต่าง", "ประตูใจ", "ไฟในใจ", "เงียบๆ คนเดียว", "หยุดตรงนี้", "เบาเบา",
                     "ดังดั่งฟ้า", "ปิดตา", "เปิดใจ", "กระจกใจ", "ท้ายซอย", "ชาร์จใจ", "ม่านฟ้า",
                     "หลังคาบ้าน", "หมอลำ", "เพื่อชีวิต", "บลูส์", "ป๊อปเกาหลี", "สตริง", "ลูกกรุง",
                     "เพลงช้า", "เพลงเพราะๆ", "เพลงสนุกๆ", "เพลงฮิต", "เพลงขับรถ", "รถติด", "ซันไลท์", "ออโต้โมบิล",
                     "เดอะ วินโดว์", "วันนี้อากาศดี", "นำทางใจ", "อุ่นใจ", "เพลงวันหยุด", "เพลงฟังสบาย",
                     # English titles and artists as a Thai speech model writes them
                     "เลิฟ สตอรี่", "ไนท์ ไดรฟ์", "ซัมเมอร์ เดย์", "บลู มูน", "เรน ออน มี", "ไอ ฟีล กู๊ด",
                     "วันส์ อะ ไทม์", "ดรีม เกิร์ล", "ฮาร์ท บีท", "โกลเด้น อาวร์", "มูนไลท์", "สตาร์ไลท์", "ซันเซ็ต",
                     "แบล็กพิงก์", "บีทีเอส", "ลิซ่า", "อีด ชีแรน", "บรูโน มาร์ส", "จัสติน บีเบอร์", "อะเดล",
                     "บิลลี่ ไอลิช", "ดูอา ลิปา", "โคลด์เพลย์", "วันไดเรกชัน", "อิมเมจิน ดราก้อนส์", "ลิงคินพาร์ก",
                     "เดอะ บีทเทิลส์", "ควีน", "ไมเคิล แจ็กสัน", "โฮล ลอตตา เลิฟ", "ซิตี้ ไลท์ส", "แบล็ก โฮล",
                     "ฟอลลิ่ง สโลว์", "ชูการ์ ราช", "ทูไนท์ ทูไนท์"]},
    "en": {"templates": ["play {x}", "play some {x}", "put on {x}", "play songs by {x}", "I want to hear {x}",
                         "play the song {x}", "play music by {x}", "put on some {x}", "can I hear {x}",
                         "play my {x} playlist", "play something by {x}"],
           "names": ["Coldplay", "Hot Chocolate", "Open Arms", "Close to You", "Stop Crying Your Heart Out",
                     "Silence", "Louder Than Words", "The Doors", "Light My Fire", "Drive",
                     "Back in Black", "Windows Down", "Up All Night", "Fans", "Heat Wave", "Cool Kids",
                     "Air Supply", "Sunroof Sessions", "Daylight", "Volume One", "Mute City", "Freeze Frame",
                     "jazz", "rock", "classical music", "lo-fi beats", "country", "road trip", "Thai pop",
                     "the radio hits", "chill", "workout", "Bodyguard", "Autopilot", "Shade", "Bad Habits",
                     "Blinding Lights", "Yellow", "Perfect", "Thunder", "Believer", "Numb", "Lisa", "BTS",
                     "Ed Sheeran", "Adele", "Queen", "Michael Jackson", "the Beatles", "Billie Eilish",
                     "Dua Lipa", "Bruno Mars", "Imagine Dragons", "Linkin Park"]},
}

# Made-up names (gen_train_data.py strings these syllables together, the same every run): a name the model has
# never seen must still be play, not none. Syllables picked so they don't spell the test sets' names.
MADE_UP_NAMES = {
    "th": {"syllables": ["ซา", "ริ", "โม", "เน", "ลู", "กา", "ทิ", "วา", "โร", "มิ", "ดา", "เค", "ไล", "นู", "พิ",
                         "โซ", "เฟ", "บี", "จู", "ฮา", "แซม", "ปอน", "เรน", "คิม", "ลอ", "แพท", "ชิ", "ยู", "มอน",
                         "เจ", "ฟิน", "ดอล", "เวย์", "บอส", "ซี", "นา"],
           "count": 80},
    "en": {"syllables": ["za", "ri", "mo", "nel", "lu", "ka", "ti", "vo", "ro", "mi", "da", "kel", "ny", "pi", "so",
                         "fe", "bri", "ju", "ha", "sam", "dor", "vin", "lio", "ret"],
           "count": 40},
}

# Music requests the car can't do: control `none`, not a random media action. Sampled on their own.
MEDIA_NONE = {
    "th": ["เพลงนี้เพลงอะไร", "ชื่อเพลงอะไร", "ใครเป็นคนร้องเพลงนี้", "คนร้องชื่ออะไรนะ", "บันทึกเพลงนี้ไว้",
           "กดถูกใจเพลงนี้", "เพิ่มเพลงนี้ในรายการโปรด", "ลบเพลงนี้", "เอาเพลงนี้ออกจากรายการ", "สร้างเพลย์ลิสต์ใหม่",
           "เพลงนี้มีความยาวเท่าไร", "อัลบั้มนี้ชื่ออะไร", "เนื้อเพลงว่าอะไร", "ดาวน์โหลดเพลงนี้", "แชร์เพลงนี้ให้เพื่อน",
           "เปิดเพลงแบบสุ่ม", "เปิดโหมดสุ่มเพลง", "เพลงถัดไปคือเพลงอะไร", "เพลงที่แล้วชื่ออะไร", "เพลงนี้ออกเมื่อไหร่",
           "เพลงนี้เหลืออีกกี่นาที", "ใครแต่งเพลงนี้", "เพลงนี้ของค่ายไหน", "ตั้งเพลงนี้เป็นเสียงเรียกเข้า",
           "เพลงนี้อยู่อัลบั้มอะไร", "บอกชื่อเพลงหน่อย"],
    "en": ["what's this song called", "what song is playing", "who is singing", "who's the artist",
           "add this to my playlist", "save this song", "like this song", "remove this song from the playlist",
           "shuffle the songs", "turn on shuffle", "how long is this song", "what album is this",
           "show me the lyrics", "download this song", "share this song", "what was the last song",
           "what's the next song", "make a new playlist", "who wrote this song", "when did this song come out",
           "how much of the song is left", "set this song as my ringtone"],
}

APPS = {
    "th": {"carplay": ["เปิด CarPlay", "เปิดคาร์เพลย์", "เข้า CarPlay", "ใช้คาร์เพลย์", "เปิดแอปเปิลคาร์เพลย์",
                       "ไปที่ CarPlay", "เปิด Apple CarPlay", "เชื่อมต่อคาร์เพลย์", "เข้าคาร์เพลย์"],
           "android_auto": ["เปิด Android Auto", "เปิดแอนดรอยด์ออโต้", "เข้า Android Auto", "ใช้แอนดรอยด์ออโต้",
                            "ไปที่ Android Auto", "เชื่อมต่อแอนดรอยด์ออโต้", "เข้าแอนดรอยด์ออโต้"]},
    "en": {"carplay": ["open CarPlay", "launch CarPlay", "start CarPlay", "go to CarPlay", "go to Apple CarPlay",
                       "CarPlay", "open Apple CarPlay", "connect CarPlay", "show CarPlay"],
           "android_auto": ["open Android Auto", "launch Android Auto", "start Android Auto", "go to Android Auto",
                            "Android Auto", "connect Android Auto", "show Android Auto"]},
}

# --------------------------------------------------------------------------- none (not a supported control)
NONE = {
    "th": ["โทรหาพ่อ", "โทรหาเพื่อน", "โทรกลับเบอร์ล่าสุด", "นำทางไปสนามบิน", "พาไปปั๊มน้ำมันที่ใกล้ที่สุด",
           "หาร้านกาแฟแถวนี้", "พรุ่งนี้อากาศเป็นยังไง", "ตอนนี้กี่โมง", "วันนี้วันอะไร", "เล่ามุกหน่อย", "สวัสดี",
           "ขอบคุณนะ", "ขับไปอีกกี่กิโล", "รถติดไหม", "อ่านข้อความล่าสุด", "ส่งข้อความหาแฟน", "ตั้งนาฬิกาปลุก",
           "เปิดไฟหน้า", "ล็อกประตู", "บีบแตร", "เปิดไฟฉุกเฉิน", "นำทางกลับบ้าน", "ไปที่ทำงาน", "หาที่จอดรถ",
           "ฝนจะตกไหม", "อืม", "เอ่อ", "ไม่มีอะไร", "ยกเลิก", "ร้องเพลงให้ฟังหน่อย", "เช็คอีเมล", "ข่าววันนี้",
           "เปิดไฟห้องโดยสาร", "ปรับกระจกมองข้าง", "เปิดที่ปัดน้ำฝน", "แบตเหลือกี่เปอร์เซ็นต์", "วิ่งได้อีกกี่กิโล"],
    "en": ["call dad", "call my friend", "call back the last number", "navigate to the airport",
           "find the nearest gas station", "find a coffee shop nearby", "what's the weather today", "what time is it",
           "what day is it", "tell me a joke", "hello", "thank you", "how far is it", "is there traffic",
           "read my messages", "send a message to John", "set an alarm", "turn on the headlights", "lock the doors",
           "honk the horn", "turn on the hazard lights", "take me home", "go to work", "find parking",
           "will it rain", "um", "never mind", "cancel", "sing me a song", "check my email", "what's the news",
           "turn on the cabin light", "adjust the side mirrors", "turn on the wipers", "how much range is left",
           "what's my battery percentage"],
}
