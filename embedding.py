import json
import os
import torch
import numpy as np

attribute_name_map = {
    "ANIMATIONINDEXROTATE": 0,
    "ANIMATIONWHEEL": 1,
    "ASSERT": 2,
    "AUARCOLORMACRO": 3,
    "AUARDIMMER": 4,
    "AUAREFFECT": 5,
    "AUAREFFECTSPEED": 6,
    "AUTOFOCUS": 7,
    "AUTOFOCUS_ADJ": 8,
    "AUTOFOCUS_DIST": 9,
    "BACKG B": 10,
    "BACKG G": 11,
    "BACKG R": 12,
    "BACKG W": 13,
    "BACKGROUNDCOLOR": 14,
    "BACKGROUNDCOLOURMIX": 15,
    "BACKGROUNDDIMMEN": 16,
    "BARNDOOR1": 17,
    "BARNDOOR2": 18,
    "BARNDOOR3": 19,
    "BARNDOOR4": 20,
    "BARNDOORMACROS": 21,
    "BARNDOORSASSEMBLY": 22,
    "BEAMSHAPER": 23,
    "BG DIM": 24,
    "BG STROBE": 25,
    "BJB": 26,
    "BJG": 27,
    "BJR": 28,
    "BJW": 29,
    "BLADE1A": 30,
    "BLADE1B": 31,
    "BLADE2A": 32,
    "BLADE2B": 33,
    "BLADE3A": 34,
    "BLADE3B": 35,
    "BLADE4A": 36,
    "BLADE4B": 37,
    "BLUEBACK": 38,
    "CCT": 39,
    "CHASE": 40,
    "CHASELEVEL": 41,
    "CHASERATE": 42,
    "CMYMACRO": 43,
    "COLOR1": 44,
    "COLOR2": 45,
    "COLOR3": 46,
    "COLORHSB1": 47,
    "COLORHSB2": 48,
    "COLORHSB3": 49,
    "COLORMACRO": 50,
    "COLORMACROS": 51,
    "COLORMIXER": 52,
    "COLORMIXER2": 53,
    "COLORMIXMSPEED": 54,
    "COLORMIXMSPEED2": 55,
    "COLORRGB1": 56,
    "COLORRGB10": 57,
    "COLORRGB11": 58,
    "COLORRGB12": 59,
    "COLORRGB13": 60,
    "COLORRGB14": 61,
    "COLORRGB15": 62,
    "COLORRGB19": 63,
    "COLORRGB2": 64,
    "COLORRGB3": 65,
    "COLORRGB4": 66,
    "COLORRGB5": 67,
    "COLORRGB6": 68,
    "COLORRGB7": 69,
    "COLORRGB8": 70,
    "COLORRGB9": 71,
    "COLORSPEED": 72,
    "COLORTEMPERATURE": 73,
    "CONTROL": 74,
    "CONTROLLER": 75,
    "CONTROLRANGE": 76,
    "COOL W (1)": 77,
    "COOL W (2)": 78,
    "CRI": 79,
    "CTC": 80,
    "CTO": 81,
    "CYMMACRO": 82,
    "DIM": 83,
    "DIM2": 84,
    "DIMBACK": 85,
    "DIMMER MODE": 86,
    "DIMMERCURVE": 87,
    "DIMSPEED": 88,
    "DIST": 89,
    "DOWNFOCUS": 90,
    "EFFECT": 91,
    "EFFECTDELAY": 92,
    "EFFECTINDEXROTATE": 93,
    "EFFECTINDEXROTATE2": 94,
    "EFFECTINDEXROTATE3": 95,
    "EFFECTINDEXROTATEMODE": 96,
    "EFFECTMACRORATE": 97,
    "EFFECTMACROS": 98,
    "EFFECTMACROS2": 99,
    "EFFECTMACSPEED": 100,
    "EFFECTSPEED": 101,
    "EFFECTWHEEL": 102,
    "EFFECTWHEEL2": 103,
    "EFFECTWHEEL3": 104,
    "FENG": 105,
    "FIXTUREGLOBALRESET": 106,
    "FLIP": 107,
    "FOCUS": 108,
    "FOCUS2": 109,
    "FOCUS2ROT": 110,
    "FOCUS3": 111,
    "FOCUSADJUST": 112,
    "FOCUSDISTANCE": 113,
    "FOCUSMODE": 114,
    "FOREGROUNDCOLOURMIX": 115,
    "FRAMEMACROS": 116,
    "FRAMEMACROSIZE": 117,
    "FRAMEMSPEED": 118,
    "FROST": 119,
    "FROST2": 120,
    "FROST3": 121,
    "FUNCTION": 122,
    "FUNTRON": 123,
    "GOBO": 124,
    "GOBO 1": 125,
    "GOBO1": 126,
    "GOBO10": 127,
    "GOBO11": 128,
    "GOBO12": 129,
    "GOBO13": 130,
    "GOBO14": 131,
    "GOBO15": 132,
    "GOBO16": 133,
    "GOBO17": 134,
    "GOBO18": 135,
    "GOBO19": 136,
    "GOBO1WHEELSELECTMSPEED": 137,
    "GOBO1_POS": 138,
    "GOBO2": 139,
    "GOBO20": 140,
    "GOBO21": 141,
    "GOBO22": 142,
    "GOBO23": 143,
    "GOBO24": 144,
    "GOBO25": 145,
    "GOBO26": 146,
    "GOBO27": 147,
    "GOBO28": 148,
    "GOBO29": 149,
    "GOBO2_MODE": 150,
    "GOBO2_POS": 151,
    "GOBO3": 152,
    "GOBO30": 153,
    "GOBO31": 154,
    "GOBO32": 155,
    "GOBO33": 156,
    "GOBO34": 157,
    "GOBO3_POS": 158,
    "GOBO4": 159,
    "GOBO5": 160,
    "GOBO6": 161,
    "GOBO7": 162,
    "GOBO8": 163,
    "GOBO9": 164,
    "GOBOMACRO": 165,
    "GOBOSPEED": 166,
    "GREENBACK": 167,
    "HUE": 168,
    "INTENSITYMACROS": 169,
    "INTENSITYMSPEED": 170,
    "IRIS": 171,
    "IRIS MACRO": 172,
    "IRIS2": 173,
    "IRISMACRO": 174,
    "IRISMODE": 175,
    "LAMP": 176,
    "LAMPCONTROL": 177,
    "LENS": 178,
    "LIGHTFROST": 179,
    "LIMEBACK": 180,
    "MACRO": 181,
    "MACROS": 182,
    "MACROS2": 183,
    "MACROS3": 184,
    "MACROS4": 185,
    "MARK": 186,
    "MASTERCONTROI": 187,
    "MODE": 188,
    "MOVEEFFECT": 189,
    "MP_ROT_X": 190,
    "MP_ROT_Y": 191,
    "MP_ROT_Z": 192,
    "MP_TR_X": 193,
    "MP_TR_Y": 194,
    "OPEN": 195,
    "OUTPUT": 196,
    "P/T SPEED": 197,
    "PAGE": 198,
    "PAN": 199,
    "PANMODE": 200,
    "PANROT": 201,
    "PANTILTSPEED": 202,
    "POSITIONMSPEED": 203,
    "POSITIONMSPEED2": 204,
    "PRISM": 205,
    "PRISM ROT": 206,
    "PRISMA": 207,
    "PRISMA1": 208,
    "PRISMA1_POS": 209,
    "PRISMA2": 210,
    "PRISMA2_POS": 211,
    "PRISMA3": 212,
    "PRISMA3_POS": 213,
    "PRISMA_POS": 214,
    "PRISMMACRO": 215,
    "PRISMZOOM": 216,
    "PTSPEED": 217,
    "PWMFREQUENCY": 218,
    "PWMFREQUENCYADJUST": 219,
    "REDBACK": 220,
    "REFLECTORADJUST": 221,
    "RELEASE": 222,
    "RESET": 223,
    "RGBMACRO": 224,
    "RGBSTROBE": 225,
    "ROLL": 226,
    "SCANRATE": 227,
    "SCROLLER": 228,
    "SHAPER ROT": 229,
    "SHUTTER": 230,
    "SPEED": 231,
    "STAGEX": 232,
    "STAGEY": 233,
    "STAGEZ": 234,
    "STATICEFFECT": 235,
    "STROBEBACK": 236,
    "STROBECOLORBLUE": 237,
    "STROBECOLORGREEN": 238,
    "STROBECOLORRED": 239,
    "STROBECOLORWHITE": 240,
    "STROBEDURATION": 241,
    "STROBEMODE": 242,
    "STROBE_RATIO": 243,
    "TILT": 244,
    "TILTMODE": 245,
    "TILTMSPEED": 246,
    "TILTROT": 247,
    "TINT": 248,
    "UPFOCUS": 249,
    "VIDEO_MODE": 250,
    "VIRTUAL_POSITION_MODE": 251,
    "VISIBLEPOINTS": 252,
    "V_ISPLT_X": 253,
    "V_ISPLT_Y": 254,
    "V_OIMAGE": 255,
    "V_OP_X": 256,
    "V_OP_Y": 257,
    "V_OP_Z": 258,
    "V_ORC_X": 259,
    "V_ORC_Y": 260,
    "V_OR_Z": 261,
    "V_OS_X": 262,
    "V_OS_Y": 263,
    "V_PLAYMODE": 264,
    "V_PRESET1": 265,
    "V_PRESET2": 266,
    "V_VSPEED": 267,
    "WARM W ": 268,
    "WARM W (2)": 269,
    "WHITE DIMMER": 270,
    "WHITESTROBE": 271,
    "WSHTTER": 272,
    "WSTROBE": 273,
    "WU": 274,
    "XSIZE": 275,
    "YAN": 276,
    "YSIZE": 277,
    "ZOOM": 278,
    "ZOOM2": 279,
    "ZOOMMSPEED": 280,
    "ZOOMPOS": 281,
    "ZOOMROT": 282,
}
class Embedding():
    def __init__(self):
        pass

    def preprocess_timecode(self, data):
        features = []
        max_sequence_length = 0

        for item in data:
            for subtrack in item["Subtrack"]:
                events = subtrack["Event"]
                sequence_length = len(events)
                max_sequence_length = max(max_sequence_length, sequence_length)

                for event in events:
                    time = float(event["time"]) if event["time"] is not None else 0.0
                    command = 1 if event["command"] == "Goto" else 0
                    pressed = 1 if event["pressed"] == "true" else 0
                    step = float(event["step"]) if event["step"] is not None else 0
                    if "cue" in event and command == 1 and pressed == 1:
                        cue = int(event["cue"][2]) if event["cue"] is not None else 0
                    else:
                        continue
                    feature = [time, cue]
                    features.append(feature)

        return torch.tensor(features, dtype = torch.int)

    def get_timecode_embedding(self, filename):
        with open(filename, "r", encoding="utf-8") as file:
            data = json.load(file)
            features = self.preprocess_timecode(data)
            return features

    def get_cue_embedding(self, filename):
        with open(filename, "r", encoding="utf-8") as file:
            data = json.load(file)
            features = self.preprocess_aligned_cue_attribute_map(data)
            return features

    def get_cue_corpus(self, filename):
        with open(filename, "r", encoding="utf-8") as file:
            data = json.load(file)
            features = self.preprocess_cue_corpus(data)
            return features

    def preprocess_cue_corpus(self, data):
        final_features = []
        for item in data:
            features = []
            # 排除时间错误的情况
            if "CueDatas" in item and type(item["CueDatas"]) == list:
                cue_datas = item["CueDatas"]
            else:
                continue
            
            # CueData内具体信息
            for cue in cue_datas:
                if "fixture_id" in cue.keys() and cue["fixture_id"] != None:
                    fixture_id = int(cue["fixture_id"])
                else:
                    continue
                if "attribute_name" in cue.keys() and cue["attribute_name"] != None:
                    attribute_name = cue["attribute_name"]
                else:
                    continue
                if "value" in cue:
                    value = cue["value"]
                    if type(value) is not float:
                        value = 0
                    else:
                        value = float(value)
                else:
                    value = 0

                # Map attribute_name to index
                attribute_index = attribute_name_map.get(attribute_name, -1)
                if attribute_index == -1:
                    raise ValueError(f"Unknown attribute_name: {attribute_name}")

                # 特征: [fixture_id, attribute_index, value]
                feature = [fixture_id, attribute_index, value]
                features.append(feature)

        # 最终数据格式
            final_features.append(features)

        return final_features

    def preprocess_aligned_cue_attribute_map(self, data):
        final_features = []
        for item in data:
            features = []
            # 排除时间错误的情况
            if item["time"] is None:
                continue
            # 时间信息
            time = float(item["time"]) / 30 / 0.96

            # CueDatas长度信息
            if "CueDatas" in item and type(item["CueDatas"]) == list:
                cue_datas = item["CueDatas"]
                cuedata_length = len(cue_datas)
            else:
                cuedata_length = 0
                continue
            
            # CueData内具体信息
            for cue in cue_datas:
                fixture_id = int(cue["fixture_id"])
                attribute_name = cue["attribute_name"]
                if "value" in cue:
                    value = cue["value"]
                    if type(value) is not float:
                        value = 0
                    else:
                        value = float(value)
                else:
                    value = 0

                # Map attribute_name to index
                attribute_index = attribute_name_map.get(attribute_name, -1)
                if attribute_index == -1:
                    raise ValueError(f"Unknown attribute_name: {attribute_name}")

                # 特征: [fixture_id, attribute_index, value]
                feature = [attribute_index, value]
                features.append(feature)

        # 最终数据格式
            final_features.append([time, cuedata_length, features])


        return final_features
    
    def preprocess_aligned_cue_onehot(self, data):
        final_features = []
        for item in data:
            features = []
            # 排除时间错误的情况
            if item["time"] is None:
                continue
            # 时间信息
            time = float(item["time"]) / 30 / 0.96

            # CueDatas长度信息
            if "CueDatas" in item and type(item["CueDatas"]) == list:
                cue_datas = item["CueDatas"]
                cuedata_length = len(cue_datas)
            else:
                cuedata_length = 0
                continue
            NUM_ATTRIBUTES = len(attribute_name_map)

            # CueData内具体信息
            for cue in cue_datas:
                fixture_id = int(cue["fixture_id"])
                attribute_name = cue["attribute_name"]
                if "value" in cue:
                    value = cue["value"]
                    if type(value) is not float:
                        value = 0
                    else:
                        value = float(value)
                else:
                    value = 0

                # Map attribute_name to index
                attribute_index = attribute_name_map.get(attribute_name, -1)
                if attribute_index == -1:
                    raise ValueError(f"Unknown attribute_name: {attribute_name}")

                # 特征: [fixture_id, attribute_index, value]
                one_hot = [0.0] * NUM_ATTRIBUTES
                one_hot[attribute_index] = value  # 值直接乘在对应位置

                features.append(one_hot)

        # 最终数据格式
            final_features.append([time, cuedata_length, features])

        return final_features

    def get_timelist(self, filename):
        with open(filename, "r", encoding="utf-8") as file:
            data = json.load(file)
        timelist = []
        for item in data:
            time = item["time"]
            if time is None:
                continue
            timelist.append(time)
        return timelist
    
    def cue_to_json(self, features, output_filename):
        data = []
        for item in features:
            time = int(item[0] * 30 * 0.96) 
            cuedata_length = item[1]
            features_list = item[2]
            
            cue_datas = []
            for feature in features_list:
                fixture_id, attribute_index, value = feature
                
                # 反向映射 attribute_index 到 attribute_name
                attribute_name = {v: k for k, v in attribute_name_map.items()}.get(attribute_index, "Unknown")

                if attribute_name == "Unknown":
                    raise ValueError(f"Unknown attribute_index: {attribute_index}")

                cue_datas.append({
                    "fixture_id": fixture_id,
                    "attribute_name": attribute_name,
                    "value": value
                })

            data.append({
                "time": time,
                "CueDatas": cue_datas
            })

        # 保存为 JSON 文件
        with open(output_filename, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=4)

        print(f"JSON file saved to {output_filename}")

        