from freeze import *
def case(text):
    # Isolated generated interface fixture with OCR coordinates. No study document or gold.
    words=[['Amendment',[35,35,112,49],[]],['to',[122,35,138,49],[]],['Registration',[145,35,240,49],[]],
           ['1.',[35,300,50,310],[]],['Name',[55,300,92,310],[]],['of',[95,300,107,310],[]],['Foreign',[112,300,161,310],[]],['Principal',[166,300,222,310],[]],
           ['2.',[510,300,527,310],[]],['Registration',[532,300,615,310],[]],['No.',[618,300,639,310],[]]]
    x=55
    for token in text.split():
        size=max(20,6*len(token));words.append([token,[x,322,x+size,333],[]]);x+=size+5
    words.extend([['3.',[35,379,51,390],[]],['Purpose',[54,379,105,390],[]]])
    return {'id':'isolated_contract_fixture','corpus':REG,'pages':[words]}
def main():
    rows=[]
    for txt,expected in [('Example Trading Ltd','value'),('None','confirmed_absent'),('','review'),('See attachment','review')]:
        d=case(txt);k=N.ROLES[1];cs,head=N.options(d,k,1,1);v=N.decide(cs,head,val(),True)
        rows.append(dict(input=txt,expected=expected,actual=v['state'],passed=v['state']==expected,output=v))
    save(R/'interface_fixtures.json',dict(scope='synthetic interface verification only',tests=rows));print([(x['expected'],x['actual']) for x in rows])
if __name__=='__main__':main()
