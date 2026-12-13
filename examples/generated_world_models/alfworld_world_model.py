import copy
import re
from typing import Any, Dict, List, Set, Tuple
from patchworld.worldmodel_base import BaseWorldModel

class AlfworldWorldModel(BaseWorldModel):

    def init_belief(self) -> dict:
        return {
            'current_location': None, 
            'visible_receptacles': [], 
            'visible_objects': [], 
            'receptacle_states': {}, 
            'inventory': [], 
            'known_entities': {}, 
            'remembered_entities': {}, 
            'room_memory': {}, 
            'wall_map': {}, 
            'visited': [], 
            'latent_variables': {}, 
            'last_action': ''
        }

    def parse_observation(self, obs_text: str) -> dict:
        """
        Parse the observation text into a structured dict.
        Handles:
        - Location/arrival lines
        - Container open/close/contents
        - Object listings on receptacles
        - Inventory lines
        - Facing lines
        - Nothing happens / generic lines
        - Mission/task headers
        """
        result = {
            'type': 'generic', 
            'location': None, 
            'receptacles': [], 
            'objects': [], 
            'inventory': [], 
            'receptacle_states': {}, 
            'facing': None, 
            'mission': None, 
            'task': None, 
            'entities': [], 
            'raw_text': obs_text
        }
        
        # Check for mission/task
        mission_match = re.search('(?:Mission|Task description|Instruction):\\s*(.+)', obs_text, re.IGNORECASE)
        if mission_match:
            result['mission'] = mission_match.group(1).strip()
            result['type'] = 'mission'
        
        # Check for "Nothing happens"
        if 'nothing happens' in obs_text.lower():
            result['type'] = 'nothing'
            return result
        
        # Check for inventory
        if 'you are carrying' in obs_text.lower():
            result['type'] = 'inventory'
            items = self._parse_entity_list(obs_text)
            result['inventory'] = items
            result['entities'] = self._parse_entities_full(obs_text)
            return result
        
        # Check for arrival
        arrival_match = re.search('You arrive at (.+?)\\.', obs_text)
        if arrival_match:
            result['type'] = 'arrival'
            location = arrival_match.group(1).strip()
            result['location'] = location
            
            # Check for receptacle state
            state_match = re.search('The (.+?) is (open|closed)', obs_text)
            if state_match:
                receptacle = state_match.group(1).strip()
                state = state_match.group(2).strip()
                result['receptacle_states'][receptacle] = {'open': state == 'open', 'contents': []}
            
            # Check for contents
            contents_match = re.search('(?:On the .+?, you see|In it, you see)\\s+(.+)', obs_text)
            if contents_match:
                contents_text = contents_match.group(1).strip().rstrip('.')
                contents = self._parse_entity_list(contents_text)
                result['objects'] = contents
                result['entities'] = self._parse_entities_full(contents_text)
                
                # Find the receptacle
                on_match = re.search('On the (.+?), you see', obs_text)
                if on_match:
                    rec = on_match.group(1).strip()
                    result['receptacle_states'][rec] = {'open': None, 'contents': contents}
                    result['receptacles'] = [rec]
                elif result['receptacle_states']:
                    for rec in result['receptacle_states']:
                        result['receptacle_states'][rec]['contents'] = contents
                        result['receptacles'] = [rec]
            return result
        
        # Check for open
        open_match = re.search('You open the (.+?)\\.', obs_text)
        if open_match:
            result['type'] = 'open'
            receptacle = open_match.group(1).strip()
            result['receptacle_states'][receptacle] = {'open': True, 'contents': []}
            
            contents_match = re.search('In it, you see (.+)', obs_text)
            if contents_match:
                contents = self._parse_entity_list(contents_match.group(1))
                result['receptacle_states'][receptacle]['contents'] = contents
                result['objects'] = contents
                result['entities'] = self._parse_entities_full(contents_match.group(1))
            return result
        
        # Check for close
        close_match = re.search('You close the (.+?)\\.', obs_text)
        if close_match:
            result['type'] = 'close'
            receptacle = close_match.group(1).strip()
            result['receptacle_states'][receptacle] = {'open': False, 'contents': []}
            return result
        
        # Check for "On the X, you see Y"
        on_match = re.search('On the (.+?), you see (.+)', obs_text)
        if on_match:
            result['type'] = 'on_receptacle'
            receptacle = on_match.group(1).strip()
            contents = self._parse_entity_list(on_match.group(2))
            result['receptacle_states'][receptacle] = {'open': None, 'contents': contents}
            result['objects'] = contents
            result['receptacles'] = [receptacle]
            result['entities'] = self._parse_entities_full(on_match.group(2))
            return result
        
        # Check for facing
        facing_match = re.search('You are facing the (.+?)\\.', obs_text)
        if facing_match:
            result['type'] = 'facing'
            facing = facing_match.group(1).strip()
            result['facing'] = facing
            
            next_match = re.search('Next to it, you see (.+)', obs_text)
            if next_match:
                contents = self._parse_entity_list(next_match.group(1))
                result['objects'] = contents
                result['entities'] = self._parse_entities_full(next_match.group(1))
            return result
        
        # Check for room scan
        if 'you are in the middle of a room' in obs_text.lower():
            result['type'] = 'room_scan'
            receptacles, objects = self._parse_room_scan(obs_text)
            result['receptacles'] = receptacles
            result['objects'] = objects
            result['entities'] = self._parse_entities_full(obs_text)
            return result
        
        # Check for move
        move_match = re.search('You move the (.+?) to the (.+?)\\.', obs_text)
        if move_match:
            result['type'] = 'move'
            obj = move_match.group(1).strip()
            target = move_match.group(2).strip()
            result['objects'] = [obj]
            result['receptacles'] = [target]
            result['entities'] = self._parse_entities_full(obs_text)
            return result
        
        # Check for pickup
        pickup_match = re.search('You pick up the (.+?) from the (.+?)\\.', obs_text)
        if pickup_match:
            result['type'] = 'pickup'
            obj = pickup_match.group(1).strip()
            source = pickup_match.group(2).strip()
            result['objects'] = [obj]
            result['receptacles'] = [source]
            result['entities'] = self._parse_entities_full(obs_text)
            return result
        
        # Check for action outcome
        action_match = re.search('You (heat|cool|clean) the (.+?) using the (.+?)\\.', obs_text)
        if action_match:
            result['type'] = 'action_outcome'
            action = action_match.group(1)
            obj = action_match.group(2).strip()
            tool = action_match.group(3).strip()
            result['objects'] = [obj]
            result['receptacles'] = [tool]
            result['entities'] = self._parse_entities_full(obs_text)
            return result
        
        # Check for help
        if 'available commands' in obs_text.lower():
            result['type'] = 'help'
            return result
        
        return result

    def _parse_entity_list(self, text: str) -> List[str]:
        """Parse a list of entities like 'a vase 1, a cup 2, and a plate 3'."""
        if not text or 'nothing' in text.lower():
            return []
        
        text = text.strip().rstrip('.')
        # Split on commas and "and" (but not "a" or "an")
        parts = re.split(r',\s*|\s+and\s+', text)
        entities = []
        
        for part in parts:
            part = part.strip()
            if not part:
                continue
            
            # Match: optional article + optional colour + noun + optional number
            match = re.match(r'^(?:a|an|the)?\s*(?:([a-z]+)\s+)?([a-z]+)\s*(\d+)?$', part, re.IGNORECASE)
            if match:
                colour = match.group(1)
                type_ = match.group(2)
                num = match.group(3)
                
                if colour:
                    entity = f'{colour} {type_}'
                else:
                    entity = type_
                
                if num:
                    entity = f'{entity} {num}'
                
                entities.append(entity)
        
        return entities

    def _parse_entities_full(self, text: str) -> List[dict]:
        """
        Parse a text segment into a list of entity dicts with colour, type, count.
        Example: "a apple 2, a egg 1, and a potato 1" ->
        [{"colour": None, "type": "apple", "count": 2},
         {"colour": None, "type": "egg", "count": 1},
         {"colour": None, "type": "potato", "count": 1}]
        """
        if not text or 'nothing' in text.lower():
            return []
        
        text = text.strip().rstrip('.')
        parts = re.split(r',\s*|\s+and\s+', text)
        entities = []
        
        for part in parts:
            part = part.strip()
            if not part:
                continue
            
            # Match: optional article + optional colour + noun + optional number
            match = re.match(r'^(?:a|an|the)?\s*(?:([a-z]+)\s+)?([a-z]+)\s*(\d+)?$', part, re.IGNORECASE)
            if match:
                colour = match.group(1)
                type_ = match.group(2)
                count = int(match.group(3)) if match.group(3) else 1
                entities.append({
                    'colour': colour.lower() if colour else None, 
                    'type': type_.lower(), 
                    'count': count
                })
        
        return entities

    def _parse_room_scan(self, obs_text: str) -> Tuple[List[str], List[str]]:
        """Parse a full room scan observation."""
        receptacles = []
        objects = []
        
        listing_match = re.search('you see (.+)', obs_text, re.IGNORECASE)
        if not listing_match:
            return (receptacles, objects)
        
        listing = listing_match.group(1).strip().rstrip('.')
        parts = re.split(r',\s*|\s+and\s+', listing)
        
        for part in parts:
            part = part.strip()
            if not part:
                continue
            
            match = re.match(r'^(?:a|an|the)?\s*(?:([a-z]+)\s+)?([a-z]+)\s*(\d+)?$', part, re.IGNORECASE)
            if match:
                colour = match.group(1)
                type_ = match.group(2)
                num = match.group(3)
                
                if colour:
                    entity = f'{colour} {type_}'
                else:
                    entity = type_
                
                if num:
                    entity = f'{entity} {num}'
                
                if self._is_receptacle(entity):
                    receptacles.append(entity)
                else:
                    objects.append(entity)
        
        return (receptacles, objects)

    def _is_receptacle(self, entity: str) -> bool:
        """Check if entity is a receptacle type."""
        receptacle_types = [
            'cabinet', 'drawer', 'fridge', 'countertop', 'diningtable', 
            'shelf', 'sinkbasin', 'stoveburner', 'garbagecan', 'microwave', 
            'toaster', 'coffeemachine', 'handtowelholder', 'towelholder', 
            'bathtubbasin', 'toilet', 'bed', 'dresser', 'desk', 'coffeetable', 
            'ottoman', 'cart', 'safe', 'sidetable', 'armchair', 'sofa', 
            'bathtub', 'shower', 'mirror', 'sink', 'stove', 'oven', 
            'dishwasher', 'washingmachine', 'dryer', 'bookshelf', 
            'nightstand', 'endtable'
        ]
        
        for rt in receptacle_types:
            if entity.startswith(rt):
                return True
        return False

    def correct_belief(self, belief_prior: dict, obs_text: str) -> dict:
        """Merge new observation into prior belief, preserving persistent memory."""
        belief = copy.deepcopy(belief_prior)
        parsed = self.parse_observation(obs_text)
        
        # If observation says "Nothing happens", don't change state
        if parsed.get('type') == 'nothing':
            belief['latent_variables']['last_obs_type'] = 'nothing'
            return belief
        
        if parsed.get('mission'):
            belief['latent_variables']['mission'] = parsed['mission']
        
        if parsed.get('location'):
            belief['current_location'] = parsed['location']
            if parsed['location'] not in belief['visited']:
                belief['visited'].append(parsed['location'])
        
        if parsed.get('facing'):
            belief['latent_variables']['agent_facing'] = parsed['facing']
        
        # Update receptacle states
        for receptacle, state in parsed.get('receptacle_states', {}).items():
            belief['receptacle_states'][receptacle] = state
            if receptacle not in belief['known_entities']:
                belief['known_entities'][receptacle] = {
                    'type': self._get_entity_type(receptacle), 
                    'attributes': [], 
                    'location': belief.get('current_location')
                }
            
            # Update remembered entities for contents
            for obj in state.get('contents', []):
                belief['remembered_entities'][obj] = {
                    'type': self._get_entity_type(obj), 
                    'attributes': [], 
                    'location': receptacle
                }
        
        if parsed.get('receptacles'):
            belief['visible_receptacles'] = parsed['receptacles']
        
        if parsed.get('objects'):
            belief['visible_objects'] = parsed['objects']
            for obj in parsed['objects']:
                belief['remembered_entities'][obj] = {
                    'type': self._get_entity_type(obj), 
                    'attributes': [], 
                    'location': belief.get('current_location')
                }
        
        if parsed.get('inventory'):
            belief['inventory'] = parsed['inventory']
        
        # Update room memory
        if belief.get('current_location'):
            room = belief['current_location']
            if room not in belief['room_memory']:
                belief['room_memory'][room] = {'receptacles': [], 'objects': []}
            
            if parsed.get('receptacles'):
                belief['room_memory'][room]['receptacles'] = list(set(
                    belief['room_memory'][room]['receptacles'] + parsed['receptacles']
                ))
            
            if parsed.get('objects'):
                belief['room_memory'][room]['objects'] = list(set(
                    belief['room_memory'][room]['objects'] + parsed['objects']
                ))
        
        if parsed.get('entities'):
            belief['latent_variables']['last_entities'] = parsed['entities']
        
        if parsed.get('type'):
            belief['latent_variables']['last_obs_type'] = parsed['type']
        
        return belief

    def _get_entity_type(self, entity: str) -> str:
        """Extract base type from entity name."""
        base = re.sub(r'\s+\d+$', '', entity)
        return base

    def readout_observation(self, belief: dict, action: str='') -> str:
        """Reconstruct observation text from structured belief."""
        if not belief:
            return 'Nothing happens.'
        
        if action:
            action_lower = action.lower().strip()
            
            if action_lower == 'inventory':
                if belief.get('inventory'):
                    items = ', '.join(belief['inventory'])
                    return f'You are carrying: {items}.'
                return 'You are not carrying anything.'
            
            elif action_lower.startswith('go to'):
                target = action_lower.replace('go to', '').strip()
                if target in belief.get('receptacle_states', {}):
                    state = belief['receptacle_states'][target]
                    state_str = 'open' if state.get('open') else 'closed'
                    contents = state.get('contents', [])
                    if contents:
                        contents_str = self._format_entity_list(contents)
                        return f'You arrive at {target}. On the {target}, you see {contents_str}.'
                    return f'You arrive at {target}. The {target} is {state_str}.'
                return f'You arrive at {target}.'
            
            elif action_lower.startswith('open'):
                target = action_lower.replace('open', '').strip()
                if target in belief.get('receptacle_states', {}):
                    state = belief['receptacle_states'][target]
                    contents = state.get('contents', [])
                    if contents:
                        contents_str = self._format_entity_list(contents)
                        return f'You open the {target}. The {target} is open. In it, you see {contents_str}.'
                    return f'You open the {target}. The {target} is open. In it, you see nothing.'
                return f'You open the {target}.'
            
            elif action_lower.startswith('close'):
                target = action_lower.replace('close', '').strip()
                return f'You close the {target}.'
            
            elif action_lower.startswith('move'):
                match = re.match(r'move (.+?) to (.+)', action_lower)
                if match:
                    obj = match.group(1).strip()
                    target = match.group(2).strip()
                    return f'You move the {obj} to the {target}.'
            
            elif action_lower.startswith('take'):
                match = re.match(r'take (.+?) from (.+)', action_lower)
                if match:
                    obj = match.group(1).strip()
                    source = match.group(2).strip()
                    return f'You pick up the {obj} from the {source}.'
                match = re.match(r'take (.+)', action_lower)
                if match:
                    obj = match.group(1).strip()
                    return f'You pick up the {obj}.'
            
            elif action_lower.startswith('examine'):
                target = action_lower.replace('examine', '').strip()
                if target in belief.get('receptacle_states', {}):
                    contents = belief['receptacle_states'][target].get('contents', [])
                    if contents:
                        contents_str = self._format_entity_list(contents)
                        return f'On the {target}, you see {contents_str}.'
                    return f'On the {target}, you see nothing.'
                return f'On the {target}, you see nothing.'
            
            elif action_lower.startswith('look'):
                if action_lower == 'look' or action_lower == 'look around':
                    facing = belief.get('latent_variables', {}).get('agent_facing')
                    if facing:
                        return f'You are facing the {facing}. Next to it, you see nothing.'
                    return self._render_full_scene(belief)
                
                target = action_lower.replace('look at', '').replace('look', '').strip()
                if target:
                    if target in belief.get('receptacle_states', {}):
                        contents = belief['receptacle_states'][target].get('contents', [])
                        if contents:
                            contents_str = self._format_entity_list(contents)
                            return f'On the {target}, you see {contents_str}.'
                        return f'On the {target}, you see nothing.'
                    return f'You are facing the {target}. Next to it, you see nothing.'
            
            elif action_lower.startswith(('heat ', 'cool ', 'clean ')):
                match = re.match(r'(heat|cool|clean)\s+(.+?)\s+with\s+(.+)', action_lower)
                if match:
                    op = match.group(1)
                    obj = match.group(2).strip()
                    tool = match.group(3).strip()
                    return f'You {op} the {obj} using the {tool}.'
            
            elif action_lower == 'help':
                return 'Available commands:\n  look:                             look around your current location\n  inventory:                        check your current inventory\n  go to (receptacle):               move to a receptacle\n  open (receptacle):                open a receptacle\n  close (receptacle):               close a receptacle\n  take (object) from (receptacle):  take an object from a receptacle\n  move (object) to (receptacle):  place an object in or on a receptacle\n  examine (something):              examine a receptacle or an object\n  use (object):                     use an object\n  heat (object) with (receptacle):  heat an object using a receptacle\n  clean (object) with (receptacle): clean an object using a receptacle\n  cool (object) with (receptacle):  cool an object using a receptacle\n  slice'
            
            else:
                return 'Nothing happens.'
        
        return self._render_full_scene(belief)

    def _format_entity_list(self, entities: List[str]) -> str:
        """Format a list of entity strings into a natural language list."""
        if not entities:
            return 'nothing'
        
        if len(entities) == 1:
            return f'a {entities[0]}'
        
        formatted = [f'a {e}' for e in entities]
        if len(formatted) == 2:
            return f'{formatted[0]} and {formatted[1]}'
        
        return ', '.join(formatted[:-1]) + f', and {formatted[-1]}'

    def _render_full_scene(self, belief: dict) -> str:
        """Render the full known scene from belief."""
        parts = []
        
        if belief.get('current_location'):
            loc = belief['current_location']
            parts.append(f'You are at {loc}.')
        
        for receptacle, state in belief.get('receptacle_states', {}).items():
            if state.get('open') is not None:
                state_str = 'open' if state['open'] else 'closed'
                contents = state.get('contents', [])
                if contents:
                    contents_str = self._format_entity_list(contents)
                    parts.append(f'The {receptacle} is {state_str}. In it, you see {contents_str}.')
                else:
                    parts.append(f'The {receptacle} is {state_str}. In it, you see nothing.')
            else:
                contents = state.get('contents', [])
                if contents:
                    contents_str = self._format_entity_list(contents)
                    parts.append(f'On the {receptacle}, you see {contents_str}.')
                else:
                    parts.append(f'On the {receptacle}, you see nothing.')
        
        if belief.get('inventory'):
            items = ', '.join(belief['inventory'])
            parts.append(f'You are carrying: {items}.')
        else:
            parts.append('You are not carrying anything.')
        
        if not parts:
            return 'Nothing happens.'
        
        return ' '.join(parts)

    def extract_valid_action_forms(self) -> dict:
        """Return canonical action templates observed in the examples."""
        return {
            'go_to': ['go to {receptacle}'], 
            'open': ['open {receptacle}'], 
            'close': ['close {receptacle}'], 
            'take': ['take {object} from {receptacle}'], 
            'move': ['move {object} to {receptacle}'], 
            'examine': ['examine {something}'], 
            'use': ['use {object}'], 
            'heat': ['heat {object} with {receptacle}'], 
            'cool': ['cool {object} with {receptacle}'], 
            'clean': ['clean {object} with {receptacle}'], 
            'inventory': ['inventory'], 
            'look': ['look', 'look around'], 
            'help': ['help']
        }

    def _strip_article(self, s: str) -> str:
        """Remove leading 'a ', 'an ', 'the ' from a string."""
        s = s.strip()
        m = re.match(r'^(?:a|an|the)\s+(.+)$', s, re.IGNORECASE)
        return m.group(1).strip() if m else s

    def _extract_go_to(self, action: str) -> str:
        m = re.match(r'^go\s+to\s+(.+)$', action, re.IGNORECASE)
        if not m:
            return ''
        return self._strip_article(m.group(1).strip())

    def _extract_open_close(self, action: str) -> str:
        m = re.match(r'^(?:open|close)\s+(.+)$', action, re.IGNORECASE)
        if not m:
            return ''
        return self._strip_article(m.group(1).strip())

    def _extract_take(self, action: str) -> Tuple[str, str]:
        m = re.match(r'^take\s+(.+?)(?:\s+from\s+(.+))?$', action, re.IGNORECASE)
        if not m:
            return ('', '')
        obj = self._strip_article(m.group(1).strip())
        source = self._strip_article(m.group(2).strip()) if m.group(2) else ''
        return (obj, source)

    def _extract_move_put(self, action: str) -> Tuple[str, str]:
        m = re.match(r'^(?:move|put|drop|place|dispose)\s+(?:down\s+)?(.+?)\s+(?:to|in|into|on(?:\s+top\s+of)?)\s+(.+)$', action, re.IGNORECASE)
        if not m:
            return ('', '')
        obj = self._strip_article(m.group(1).strip())
        target = self._strip_article(m.group(2).strip())
        return (obj, target)

    def _extract_examine(self, action: str) -> str:
        m = re.match(r'^examine\s+(.+)$', action, re.IGNORECASE)
        if not m:
            return ''
        return self._strip_article(m.group(1).strip())

    def _extract_use(self, action: str) -> str:
        m = re.match(r'^use\s+(.+)$', action, re.IGNORECASE)
        if not m:
            return ''
        return self._strip_article(m.group(1).strip())

    def _extract_heat_cool_clean(self, action: str) -> Tuple[str, str, str]:
        m = re.match(r'^(heat|cool|clean)\s+(.+?)\s+with\s+(.+)$', action, re.IGNORECASE)
        if not m:
            return ('', '', '')
        op = m.group(1).lower()
        obj = self._strip_article(m.group(2).strip())
        tool = self._strip_article(m.group(3).strip())
        return (op, obj, tool)

    def _extract_pick_up(self, action: str) -> Tuple[str, str]:
        m = re.match(r'^pick\s+up\s+(.+?)(?:\s+from\s+(.+))?$', action, re.IGNORECASE)
        if not m:
            return ('', '')
        obj = self._strip_article(m.group(1).strip())
        source = self._strip_article(m.group(2).strip()) if m.group(2) else ''
        return (obj, source)

    def _extract_look_at(self, action: str) -> str:
        m = re.match(r'^look\s+(?:at\s+)?(.+)$', action, re.IGNORECASE)
        if not m:
            return ''
        return self._strip_article(m.group(1).strip())

    def _extract_drop(self, action: str) -> Tuple[str, str]:
        m = re.match(r'^drop\s+(.+?)(?:\s+(?:in|into|on)\s+(.+))?$', action, re.IGNORECASE)
        if not m:
            return ('', '')
        obj = self._strip_article(m.group(1).strip())
        target = self._strip_article(m.group(2).strip()) if m.group(2) else ''
        return (obj, target)

    def _extract_place(self, action: str) -> Tuple[str, str]:
        m = re.match(r'^place\s+(.+?)\s+(?:in|into|on)\s+(.+)$', action, re.IGNORECASE)
        if not m:
            return ('', '')
        obj = self._strip_article(m.group(1).strip())
        target = self._strip_article(m.group(2).strip())
        return (obj, target)

    def _extract_dispose(self, action: str) -> Tuple[str, str]:
        m = re.match(r'^dispose\s+(.+?)\s+(?:in|into)\s+(.+)$', action, re.IGNORECASE)
        if not m:
            return ('', '')
        obj = self._strip_article(m.group(1).strip())
        target = self._strip_article(m.group(2).strip())
        return (obj, target)

    def _apply_go_to(self, belief: dict, target: str) -> dict:
        """go to <X>: move agent to target, set facing."""
        belief['current_location'] = target
        belief['latent_variables']['agent_facing'] = target
        if target not in belief['receptacle_states']:
            belief['receptacle_states'][target] = {'open': None, 'contents': []}
        if target not in belief['known_entities']:
            belief['known_entities'][target] = {
                'type': self._get_entity_type(target), 
                'attributes': [], 
                'location': target
            }
        return belief

    def _apply_open(self, belief: dict, target: str) -> dict:
        """open <X>: set open=True, contents observed."""
        if target not in belief['receptacle_states']:
            belief['receptacle_states'][target] = {'open': True, 'contents': []}
        else:
            belief['receptacle_states'][target]['open'] = True
        return belief

    def _apply_close(self, belief: dict, target: str) -> dict:
        """close <X>: set open=False, contents hidden."""
        if target not in belief['receptacle_states']:
            belief['receptacle_states'][target] = {'open': False, 'contents': []}
        else:
            belief['receptacle_states'][target]['open'] = False
            belief['receptacle_states'][target]['contents'] = []
        return belief

    def _apply_take(self, belief: dict, obj: str, source: str='') -> dict:
        """take <X> [from <Y>]: move object to inventory."""
        if source and source in belief['receptacle_states']:
            contents = belief['receptacle_states'][source].get('contents', [])
            if obj in contents:
                contents.remove(obj)
                belief['receptacle_states'][source]['contents'] = contents
        
        if obj not in belief['inventory']:
            belief['inventory'].append(obj)
        
        belief['remembered_entities'][obj] = {
            'type': self._get_entity_type(obj), 
            'attributes': [], 
            'location': 'inventory'
        }
        return belief

    def _apply_move_put(self, belief: dict, obj: str, target: str) -> dict:
        """move/put/drop/place/dispose <X> to/in/on <Y>: move object from inventory to target."""
        if obj in belief['inventory']:
            belief['inventory'].remove(obj)
        
        if target not in belief['receptacle_states']:
            belief['receptacle_states'][target] = {'open': None, 'contents': []}
        
        if obj not in belief['receptacle_states'][target].get('contents', []):
            belief['receptacle_states'][target]['contents'].append(obj)
        
        belief['remembered_entities'][obj] = {
            'type': self._get_entity_type(obj), 
            'attributes': [], 
            'location': target
        }
        return belief

    def _apply_examine(self, belief: dict, target: str) -> dict:
        """examine <X>: observe contents of a receptacle."""
        if target not in belief['receptacle_states']:
            belief['receptacle_states'][target] = {'open': None, 'contents': []}
        return belief

    def _apply_look(self, belief: dict) -> dict:
        """look: observe facing and nearby contents."""
        return belief

    def _apply_inventory(self, belief: dict) -> dict:
        """inventory: observe inventory."""
        return belief

    def _apply_help(self, belief: dict) -> dict:
        """help: no state change."""
        return belief

    def _apply_use(self, belief: dict, target: str) -> dict:
        """use <X>: no state change (tool use)."""
        return belief

    def _apply_heat_cool_clean(self, belief: dict, op: str, obj: str, tool: str) -> dict:
        """heat/cool/clean <X> with <Y>: set object state attribute."""
        if obj not in belief['remembered_entities']:
            belief['remembered_entities'][obj] = {
                'type': self._get_entity_type(obj), 
                'attributes': [], 
                'location': 'unknown'
            }
        
        attrs = belief['remembered_entities'][obj].get('attributes', [])
        if op == 'heat':
            attrs = [a for a in attrs if a != 'cooled'] + ['heated']
        elif op == 'cool':
            attrs = [a for a in attrs if a != 'heated'] + ['cooled']
        elif op == 'clean':
            attrs = [a for a in attrs if a != 'dirty'] + ['clean']
        
        belief['remembered_entities'][obj]['attributes'] = list(set(attrs))
        return belief

    def _apply_pick_up(self, belief: dict, obj: str, source: str='') -> dict:
        """pick up <X> [from <Y>]: move object to inventory."""
        return self._apply_take(belief, obj, source)

    def _apply_drop(self, belief: dict, obj: str, target: str='') -> dict:
        """drop <X> [in/on <Y>]: move object from inventory to target or current location."""
        if not target:
            target = belief.get('current_location', 'floor')
        return self._apply_move_put(belief, obj, target)

    def _apply_place(self, belief: dict, obj: str, target: str) -> dict:
        """place <X> in/on <Y>: move object from inventory to target."""
        return self._apply_move_put(belief, obj, target)

    def _apply_dispose(self, belief: dict, obj: str, target: str) -> dict:
        """dispose <X> in/into <Y>: move object from inventory to target."""
        return self._apply_move_put(belief, obj, target)

    def predict_belief(self, belief: dict, action: str) -> dict:
        """Apply the causal operator for the given action family."""
        next_belief = copy.deepcopy(belief)
        action_lower = action.lower().strip()
        action_lower = re.sub(r'^action\s*:\s*', '', action_lower, flags=re.IGNORECASE)
        action_lower = re.sub(r'^action\s+', '', action_lower, flags=re.IGNORECASE)
        
        if action_lower in ('thought', 'action'):
            return next_belief
        
        if action_lower == 'inventory':
            return self._apply_inventory(next_belief)
        elif action_lower in ('look', 'look around'):
            return self._apply_look(next_belief)
        elif action_lower == 'help':
            return self._apply_help(next_belief)
        elif action_lower.startswith('go to '):
            target = self._extract_go_to(action_lower)
            if target:
                return self._apply_go_to(next_belief, target)
        elif action_lower.startswith('open '):
            target = self._extract_open_close(action_lower)
            if target:
                return self._apply_open(next_belief, target)
        elif action_lower.startswith('close '):
            target = self._extract_open_close(action_lower)
            if target:
                return self._apply_close(next_belief, target)
        elif action_lower.startswith('take '):
            obj, source = self._extract_take(action_lower)
            if obj:
                return self._apply_take(next_belief, obj, source)
        elif action_lower.startswith('pick up '):
            obj, source = self._extract_pick_up(action_lower)
            if obj:
                return self._apply_pick_up(next_belief, obj, source)
        elif action_lower.startswith(('move ', 'put ', 'drop ', 'place ', 'dispose ')):
            obj, target = self._extract_move_put(action_lower)
            if obj and target:
                return self._apply_move_put(next_belief, obj, target)
            if action_lower.startswith('drop '):
                obj, target = self._extract_drop(action_lower)
                if obj:
                    return self._apply_drop(next_belief, obj, target)
            if action_lower.startswith('place '):
                obj, target = self._extract_place(action_lower)
                if obj and target:
                    return self._apply_place(next_belief, obj, target)
            if action_lower.startswith('dispose '):
                obj, target = self._extract_dispose(action_lower)
                if obj and target:
                    return self._apply_dispose(next_belief, obj, target)
        elif action_lower.startswith('examine '):
            target = self._extract_examine(action_lower)
            if target:
                return self._apply_examine(next_belief, target)
        elif action_lower.startswith('use '):
            target = self._extract_use(action_lower)
            if target:
                return self._apply_use(next_belief, target)
        elif action_lower.startswith('look '):
            target = self._extract_look_at(action_lower)
            if target:
                return self._apply_look(next_belief)
        elif action_lower.startswith(('heat ', 'cool ', 'clean ')):
            op, obj, tool = self._extract_heat_cool_clean(action_lower)
            if op and obj and tool:
                return self._apply_heat_cool_clean(next_belief, op, obj, tool)
        
        return next_belief

    def predict_observation(self, belief: dict, action: str) -> str:
        """Predict the observation text for a given action."""
        next_belief = self.predict_belief(belief, action)
        return self.readout_observation(next_belief, action)