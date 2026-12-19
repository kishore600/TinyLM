import numpy as np

data_path = "data/names.txt"
context_len = 3 #how many prev char model can see
seed = 42 #fixed seed, so the split is always the same


#read all the names
def ReadNames(path = data_path):
    names = []
    with open(path) as f:
        for line in f:
            name = line.strip()
            if(name != ""):
                names.append(name)
    return names

# build the vocablary of all the characters that occur in the dataset
def BuildVocab(names):
    letters = sorted(set("".join(names)))
    stoi = {ch : i for i , ch in enumerate(letters,start=1)}
    stoi["."] = 0 #add the special character for start and end of name
    itos = {i:ch for ch,i in stoi.items()}
    return stoi, itos

#Shuffle with a fixed seed, then split 80 / 10 / 10 BY NAME -------
def Split_names(names,seed = seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(names))
    shuffled = [names[i] for i in order]
    n = len(shuffled)
    n1,n2 = int(n*0.8),int(n*0.9)
    return shuffled[:n1],shuffled[n1:n2],shuffled[n2:]

#Slide a 3-character window over each name 
def BuildExamples(names,stoi,context_len = context_len):
    x,y = [],[]
    for name in names:
        context = [0]*context_len  # starts as "..."
        for ch in name + ".": #final '.' = "stop here"
            ix = stoi[ch] 
            x.append(context) # what is model seen in the window
            y.append(ix) # what is the model must predict
            context = context[1:] + [ix] #the new list dop oldest, add the new one
    return np.array(x, dtype=np.int64), np.array(y, dtype=np.int64)

#Turn a row of indexes back into letters --------------------------------
def decode(indexes, itos):
    return "".join(itos[int(i)] for i in indexes)

def load_data(path=data_path, context_len=context_len, seed=seed):
    names = ReadNames(path)
    stoi, itos = BuildVocab(names)
    train_names, val_names, test_names = Split_names(names, seed)
    return {
        "stoi": stoi,
        "itos": itos,
        "vocab_size": len(stoi),
        "split_names": (train_names, val_names, test_names),
        "train": BuildExamples(train_names, stoi, context_len),   # (X, Y)
        "val": BuildExamples(val_names, stoi, context_len),
        "test": BuildExamples(test_names, stoi, context_len),
    }

if __name__ == "__main__":
    names = ReadNames(data_path)
    print("names",len(names),"first 10:",names[:10],
          "shortest",min(len(n) for n in names),"highest",max(len(n) for n in names))
    stoi, itos = BuildVocab(names)
    print("vocab size:", len(stoi),
          "| stoi['.'] =", stoi["."], "| stoi['a'] =", stoi["a"],
          "| stoi['z'] =", stoi["z"], "| itos[13] =", itos[13])
    # The hand-made 'kishore' example from the guide must come out exactly right
    x,y = BuildExamples(["kishore"], stoi, context_len)
    assert x.tolist() == [[0, 0, 0], [0, 0, 11], [0, 11, 9], [11, 9, 19], [9, 19, 8], [19, 8, 15], [8, 15, 18], [15, 18, 5]]
    assert y.tolist() == [11, 9, 19, 8,15, 18, 5, 0]
    print("kishore check passed")
    data = load_data(data_path, context_len, seed)
    train_names, val_names, test_names = data["split_names"]
    print("first five shuffled:", train_names[:5])
    print("split (names):", len(train_names), len(val_names), len(test_names))
    print("first six training rows:")
    X, Y = data["train"]
    for i in range(6):
        print(f"  {decode(X[i], itos)} -> {itos[int(Y[i])]}")