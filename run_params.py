import sys
k = int(sys.argv[1])
D = ['devops','email','CRM','finance','files','calendar','repos','telecom ops','shopping','healthcare admin','HR','smart home','travel','databases','logistics','cloud billing']
L = ['A B C','D E F','G H J','K L M','N O P','Q R S','T U V','W X Y','Z A E','B D H','C F K','L R T']
M = ['environment','recipient','amount limit','time window','file type','team','region','role','scope']
print('DOMAINS (10 cards each, written in blocks: cards 1-10 first domain, 11-20 second, 21-30 third):', ', '.join(D[(3*(k-1)+i) % 16] for i in range(3)))
print('FAKE NAMES start with these letters only:', L[(k-1) % 12])
print('INCLUDE at least 4 cards for each of these mechanisms:', ', '.join(M[(4*(k-1)+i) % 9] for i in range(4)))
