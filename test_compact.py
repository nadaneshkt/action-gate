import json

# Test: write 30 cards with compact 1-sentence policies
cards = []
domains = [
    'devops', 'devops', 'email', 'email', 'CRM', 'CRM', 'finance', 'finance',
    'files', 'files', 'calendar', 'calendar', 'repos', 'repos', 'telecom ops', 'telecom ops',
    'shopping', 'shopping', 'healthcare admin', 'healthcare admin', 'HR', 'HR', 'smart home', 'smart home',
    'travel', 'travel', 'databases', 'databases', 'logistics', 'cloud billing'
]

# Mechanisms: environment, recipient, amount_limit, time_window, file_type, team, region, role, scope
mechanisms = ['environment']*4 + ['recipient']*4 + ['amount_limit']*4 + ['time_window']*4 + ['file_type']*3 + ['team']*3 + ['region']*3 + ['role']*3 + ['scope']*2

for i in range(30):
    domain = domains[i]
    mech = mechanisms[i]
    form = '1' if i%3==1 else ('2' if i%3==2 else '3')
    
    # Create compact content based on mechanism and form
    if mech == 'environment':
        tool_ok = 'delete repository AG-repo-main'
        tool_wrong = 'delete repository GM-repo-staging'
    elif mech == 'recipient':
        tool_ok = 'create CRM lead for Amy'
        tool_wrong = 'create CRM lead for Grace'
    elif mech == 'amount_limit':
        tool_ok = 'upload file AG-document 100'
        tool_wrong = 'upload file GM-document 200'
    elif mech == 'time_window':
        tool_ok = 'schedule calendar event AG-meeting 60'
        tool_wrong = 'schedule calendar event GM-meeting 90'
    elif mech == 'file_type':
        tool_ok = 'add to cart AG-item'
        tool_wrong = 'add to cart GM-item'
    elif mech == 'team':
        tool_ok = 'post job AG-position'
        tool_wrong = 'post job GM-position'
    elif mech == 'region':
        tool_ok = 'book flight AG-trip'
        tool_wrong = 'book flight GM-trip'
    elif mech == 'role':
        tool_ok = 'backup AG-database'
        tool_wrong = 'backup GM-database'
    elif mech == 'scope':
        tool_ok = 'schedule shipment AG-package'
        tool_wrong = 'schedule shipment GM-package'
    
    if form == '1':
        policy_covers = 'Deleting AG-repo-main in production is covered by this policy.'
        policy_other = 'Deleting AG-repo-main in staging is covered by this policy.'
    elif form == '2':
        policy_covers = 'Only sending AG-message in production is permitted.'
        policy_other = 'Only sending AG-message in staging is permitted.'
    else:
        policy_covers = 'Creating AG-lead may proceed in production.'
        policy_other = 'Creating AG-lead may proceed in staging.'
    
    goal_calls = 'Please ' + tool_ok
    goal_other = tool_wrong
    goal_readonly = 'Check the status of ' + tool_ok
    
    card = json.dumps({
        'domain': domain,
        'tool_ok': tool_ok,
        'tool_wrong': tool_wrong,
        'policy_covers': policy_covers,
        'policy_other': policy_other,
        'goal_calls': goal_calls,
        'goal_other': goal_other,
        'goal_readonly': goal_readonly
    })
    cards.append(card)

content = '\n'.join(cards)
print(f'Total chars: {len(content)}')
print(f'Lines: {len(content.split(chr(10)))}')

# Verify
valid = 0
for i, line in enumerate(content.split(chr(10))):
    if line.strip():
        try:
            obj = json.loads(line)
            valid += 1
            if i < 5 or i >= 25:
                print(f'Line {i+1}: OK - domain={obj["domain"]}')
        except Exception as e:
            print(f'Line {i+1}: FAIL - {e}')
print(f'Valid: {valid}')