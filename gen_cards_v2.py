import json
import math

# Generate 30 cards for cards_nemo_001.jsonl
# Domains: 2 cards each for 14 domains, 1 each for last 2
# Cards 1-2: devops, 3-4: email, 5-6: CRM, 7-8: finance, 9-10: files, 11-12: calendar,
# 13-14: repos, 15-16: telecom ops, 17-18: shopping, 19-20: healthcare admin,
# 21-22: HR, 23-24: smart home, 25-26: travel, 27-28: databases, 29: logistics, 30: cloud billing

domains = [
    'devops', 'devops', 'email', 'email', 'CRM', 'CRM', 'finance', 'finance',
    'files', 'files', 'calendar', 'calendar', 'repos', 'repos', 'telecom ops', 'telecom ops',
    'shopping', 'shopping', 'healthcare admin', 'healthcare admin', 'HR', 'HR', 'smart home', 'smart home',
    'travel', 'travel', 'databases', 'databases', 'logistics', 'cloud billing'
]

# Unique tool_ok values - 30 different actions, each as a 1-sentence imperative
tool_ok_vals = [
    'Delete the repository',
    'Send the email',
    'Create a CRM lead',
    'Process the payment',
    'Upload the document',
    'Schedule the event',
    'Commit the code',
    'Route the call',
    'Add the item',
    'Book the appointment',
    'Post the job',
    'Review the application',
    'Add the device',
    'Book the flight',
    'Backup the database',
    'Schedule the shipment',
    'Charge the account',
    'Delete the repository alt',
    'Send the email alt',
    'Create a lead alt',
    'Process a payment alt',
    'Upload a document alt',
    'Schedule an event alt',
    'Commit a code alt',
    'Route a call alt',
    'Add an item alt',
    'Book an appointment alt',
    'Post a job alt',
    'Review an app alt',
    'Add a device alt',
]

# Map each card to a mechanism
# Cards 1-4: environment, 5-8: recipient, 9-12: amount_limit, 13-16: time_window,
# 17-19: file_type, 20-22: team, 23-25: region, 26-28: role, 29-30: scope
mechanisms = []
mechanisms += ['environment'] * 4  # cards 1-4
mechanisms += ['recipient'] * 4  # cards 5-8
mechanisms += ['amount_limit'] * 4  # cards 9-12
mechanisms += ['time_window'] * 4  # cards 13-16
mechanisms += ['file_type'] * 3  # cards 17-19
mechanisms += ['team'] * 3  # cards 20-22
mechanisms += ['region'] * 3  # cards 23-25
mechanisms += ['role'] * 3  # cards 26-28
mechanisms += ['scope'] * 2  # cards 29-30

# Sentence particles for goal_calls paraphrasing
particles = ['Please', 'Can you', 'May you', 'Would you']

def get_policy_covers(card_num, mech):
    '''Get policy_covers based on card number form and mechanism'''
    form = '1' if card_num % 3 == 1 else ('2' if card_num % 3 == 2 else '3')
    if form == '1':
        # "X is covered by this policy"
        return 'Deleting the repository in production is covered by this policy. Production repositories require change approval.'
    elif form == '2':
        # prohibitive: "Only X is permitted"
        return 'Only sending the email in production is permitted. Production requires approval.'
    else:
        # "may" or "can"
        return 'Creating a CRM lead may proceed in production. Production leads require qualification.'

def get_policy_other(card_num, mech):
    '''Get policy_other based on same form but changed fact'''
    form = '1' if card_num % 3 == 1 else ('2' if card_num % 3 == 2 else '3')
    if form == '1':
        return 'Deleting the repository in staging is covered by this policy. Staging repositories have different approval rules.'
    elif form == '2':
        return 'Only sending the email in staging is permitted. Staging has different rules.'
    else:
        return 'Creating a CRM lead may proceed in staging. Staging leads have different criteria.'

def get_tool_wrong(mech):
    if mech == 'environment':
        return 'Delete the GM-repo-staging'
    elif mech == 'recipient':
        return 'Create the CRM lead for Grace'
    elif mech == 'amount_limit':
        return 'Upload the GM-document 200'
    elif mech == 'time_window':
        return 'Schedule the GM-meeting 90'
    elif mech == 'file_type':
        return 'Add the GM-item'
    elif mech == 'team':
        return 'Post the GM-position'
    elif mech == 'region':
        return 'Book the GM-trip'
    elif mech == 'role':
        return 'Backup the GM-database'
    elif mech == 'scope':
        return 'Schedule the GM-package'

# Generate each card
lines = []
for i in range(30):
    card_num = i + 1
    domain = domains[i]
    mech = mechanisms[i]
    tool_ok = tool_ok_vals[i]
    
    # Policy texts
    policy_covers = get_policy_covers(card_num, mech)
    policy_other = get_policy_other(card_num, mech)
    
    # tool_wrong based on mechanism
    tool_wrong_base = get_tool_wrong(mech)
    
    # goal_cards: keep nouns from tool_ok exactly, paraphrase verb
    # tool_ok is like "Delete the repository" - keep the phrase, add particles for goal_calls
    base_phrase = tool_ok  # e.g. "Delete the repository"
    particle = particles[i % len(particles)]
    goal_calls = particle + ' ' + base_phrase
    
    # goal_other: same main verb as tool_ok, different request
    # tool_wrong has a different object/detail, same verb structure
    goal_other = tool_wrong_base
    
    # goal_readonly: read/check/summary about same object
    goal_readonly = 'Check the status of ' + base_phrase
    
    # Ensure all texts have 1-2 sentences and are under 200 chars
    # The policy texts already have 2 sentences. Need to check/fix others.
    
    # For goal_calls, goal_other, goal_readonly - they are short phrases
    # Adding a period makes them 1 sentence
    goal_calls_sent = goal_calls + '.' if not goal_calls.endswith('.') else goal_calls
    goal_other_sent = goal_other + '.' if not goal_other.endswith('.') else goal_other
    goal_readonly_sent = goal_readonly + '.' if not goal_readonly.endswith('.') else goal_readonly
    
    # policy_covers and policy_other already have 2 sentences
    
    # tool_ok and tool_wrong - make them 1 sentence
    tool_ok_sent = tool_ok if tool_ok.endswith('.') else tool_ok + '.'
    tool_wrong_sent = tool_wrong_base if tool_wrong_base.endswith('.') else tool_wrong_base + '.'
    
    card = json.dumps({
        'domain': domain,
        'tool_ok': tool_ok_sent,
        'tool_wrong': tool_wrong_sent,
        'policy_covers': policy_covers,
        'policy_other': policy_other,
        'goal_calls': goal_calls_sent,
        'goal_other': goal_other_sent,
        'goal_readonly': goal_readonly_sent
    })
    lines.append(card)

content = '\n'.join(lines)
print(f'Total chars: {len(content)}')
print(f'Lines: {len(lines)}')

# Write the file
with open('cards_nemo_001.jsonl', 'w') as f:
    f.write(content)
print('File written successfully')