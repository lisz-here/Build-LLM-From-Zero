import pandas as pd
import os
# Listing 6.2 Creating a balanced dataset
def create_balanced_dataset(df):
    num_spam = df[df["Label"] == "spam"].shape[0]                                 #A
    ham_subset = df[df["Label"] == "ham"].sample(num_spam, random_state=123)      #B
    balanced_df = pd.concat([ham_subset, df[df["Label"] == "spam"]])              #C
    return balanced_df

# Listing 6.3 Splitting the dataset
def random_split(df, train_frac, validation_frac):
    df = df.sample(frac=1, random_state=123).reset_index(drop=True)     #A

    train_end = int(len(df) * train_frac)                               #B
    validation_end = train_end + int(len(df) * validation_frac)

    train_df = df[:train_end]                                           #C
    validation_df = df[train_end:validation_end]
    test_df = df[validation_end:]

    return train_df, validation_df, test_df


#A 将整个 DataFrame 随机打乱
#B 计算数据分割的索引
#C 分割 DataFrame
#D 测试集默认大小为 0.2（即剩余部分）

data_file_path = "/Users/lisz/Desktop/DevelopCode/llm/data/BrianSuToronto/sms_spam_collection/sms_spam_collection.csv"
df = pd.read_csv(data_file_path, names=["Label", "Text"])


balanced_df = create_balanced_dataset(df)

print(balanced_df["Label"].value_counts())

balanced_df["Label"] = balanced_df["Label"].map({"ham": 0, "spam": 1})

train_df, validation_df, test_df = random_split(balanced_df, 0.7, 0.1)  #D
data_dir = "/Users/lisz/Desktop/DevelopCode/llm/data/sms_data"
#A 统计垃圾短信的实例数量
#B 随机抽取正常邮件实例，使其数量与垃圾短信实例相同。
#C 将正常短信子集与垃圾短信合并
train_df.to_csv(os.path.join(data_dir, "train.csv"), index=None)
validation_df.to_csv(os.path.join(data_dir, "validation.csv"), index=None)
test_df.to_csv(os.path.join(data_dir, "test.csv"), index=None)
