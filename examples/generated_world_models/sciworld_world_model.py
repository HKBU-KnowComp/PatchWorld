import copy
import re
from typing import Any, Dict, List, Set, Tuple
from patchworld.worldmodel_base import BaseWorldModel

class SciworldWorldModel(BaseWorldModel):

    def init_belief(self) -> dict:
        return {'current_room': None, 'inventory': [], 'doors': {}, 'containers': {}, 'objects': {}, 'measurements': {}, 'substances': {}, 'room_memory': {}, 'known_entities': [], 'remembered_entities': [], 'visited': [], 'latent_variables': {}, 'task': '', 'mission': '', 'wait_counter': 0, 'active_devices': {}, 'connections': []}

    def parse_observation(self, obs_text: str) -> dict:
        parsed = {'entities': [], 'rooms': [], 'doors': [], 'containers': [], 'inventory': [], 'mission': '', 'task': '', 'state_changes': [], 'measurements': {}, 'raw_text': obs_text}
        mission_match = re.search('Mission:\\s*(.+)', obs_text)
        if mission_match:
            parsed['mission'] = mission_match.group(1).strip()
        task_match = re.search('Task description:\\s*\\n?(.+)', obs_text)
        if task_match:
            parsed['task'] = task_match.group(1).strip()
        room_pattern = '(?:This room|This outside location) is called the ([^.\\n]+)\\.'
        for room_match in re.finditer(room_pattern, obs_text):
            room_name = room_match.group(1).strip()
            parsed['rooms'].append(room_name)
        door_pattern = 'A door to the ([^\\(]+) \\(that is (open|closed)\\)'
        for door_match in re.finditer(door_pattern, obs_text):
            door_name = door_match.group(1).strip()
            door_state = door_match.group(2).strip()
            parsed['doors'].append({'name': door_name, 'state': door_state})
        container_pattern = '([\\w\\s]+) \\(containing ([^\\)]*)\\)'
        for container_match in re.finditer(container_pattern, obs_text):
            container_name = container_match.group(1).strip()
            contents = container_match.group(2).strip()
            parsed['containers'].append({'name': container_name, 'contents': contents})
        inventory_section = re.search('In your inventory, you see:\\s*\\n(.*?)(?:\\n\\n|\\Z)', obs_text, re.DOTALL)
        if inventory_section:
            for line in inventory_section.group(1).split('\n'):
                line = line.strip()
                if line and (not line.startswith('the agent')):
                    parsed['inventory'].append(line)
        object_pattern = '(?:a|an|the)\\s+((?:[\\w\\s]+?)\\s+(?:[\\w]+))(?:\\s+\\(([^)]*)\\))?'
        for obj_match in re.finditer(object_pattern, obs_text):
            desc = obj_match.group(1).strip()
            attrs = obj_match.group(2).strip() if obj_match.group(2) else ''
            entity = {'desc': desc, 'attributes': attrs}
            parsed['entities'].append(entity)
        state_patterns = ['The (.+?) is now (open|closed|activated|deactivated)', 'You move to the (.+?)\\.', 'You move the (.+?) to the (.+?)\\.', 'You focus on the (.+?)\\.', 'You decide to wait for (\\d+) iterations']
        for pattern in state_patterns:
            for state_match in re.finditer(pattern, obs_text):
                parsed['state_changes'].append(state_match.group(0))
        measurement_pattern = 'a (.+?), currently reading a temperature of ([\\d.]+) degrees celsius'
        for meas_match in re.finditer(measurement_pattern, obs_text):
            parsed['measurements'] = {'device': meas_match.group(1).strip(), 'temperature': float(meas_match.group(2))}
        return parsed

    def correct_belief(self, belief_prior: dict, obs_text: str) -> dict:
        belief = copy.deepcopy(belief_prior)
        parsed = self.parse_observation(obs_text)
        if parsed['mission']:
            belief['mission'] = parsed['mission']
        if parsed['task']:
            belief['task'] = parsed['task']
        for room in parsed['rooms']:
            if room not in belief['visited']:
                belief['visited'].append(room)
            belief['current_room'] = room
            belief['room_memory'].setdefault(room, {'objects': [], 'doors': []})
        for door in parsed['doors']:
            door_name = door['name']
            belief['doors'][door_name] = door['state']
            if belief['current_room']:
                belief['room_memory'].setdefault(belief['current_room'], {'objects': [], 'doors': []})
                belief['room_memory'][belief['current_room']]['doors'].append(door_name)
        for container in parsed['containers']:
            container_name = container['name']
            belief['containers'][container_name] = {'contents': container['contents'], 'state': 'open' if 'open' in obs_text else 'closed'}
        if parsed['inventory']:
            belief['inventory'] = parsed['inventory']
        noise_words = {'a', 'an', 'the', 'also', 'and', 'but', 'or', 'for', 'nor', 'on', 'at', 'to', 'from', 'by', 'with', 'in', 'of', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'shall', 'should', 'may', 'might', 'must', 'can', 'could', 'this', 'that', 'these', 'those', 'there', 'here', 'it', 'its', 'you', 'your', 'i', 'me', 'my', 'we', 'our', 'they', 'them', 'their', 'he', 'him', 'his', 'she', 'her', 'not', 'no', 'yes', 'ok', 'okay', 'please', 'thank', 'thanks', 'action', 'input', 'known', 'matches', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'also', 'ambiguous', 'arthur', 'artist', 'blank', 'bulb', 'cancel', 'conan', 'connected', 'deactivated'}
        for entity in parsed['entities']:
            desc = entity['desc']
            desc = desc.strip()
            desc = re.sub('\\s+(?:is|are)$', '', desc)
            words = desc.split()
            filtered_words = [w for w in words if w.lower() not in noise_words]
            if not filtered_words:
                continue
            desc = ' '.join(filtered_words)
            if desc and desc not in ['a', 'an', 'the']:
                if desc not in belief['known_entities']:
                    belief['known_entities'].append(desc)
                belief['objects'][desc] = entity
        if parsed['measurements']:
            belief['measurements'].update(parsed['measurements'])
        for change in parsed['state_changes']:
            if 'now open' in change:
                match = re.search('The (.+?) is now open', change)
                if match:
                    target = match.group(1).strip()
                    if target in belief['doors']:
                        belief['doors'][target] = 'open'
                    elif target in belief['containers']:
                        belief['containers'][target]['state'] = 'open'
            elif 'now closed' in change:
                match = re.search('The (.+?) is now closed', change)
                if match:
                    target = match.group(1).strip()
                    if target in belief['doors']:
                        belief['doors'][target] = 'closed'
                    elif target in belief['containers']:
                        belief['containers'][target]['state'] = 'closed'
            elif 'now activated' in change:
                match = re.search('The (.+?) is now activated', change)
                if match:
                    target = match.group(1).strip()
                    belief['active_devices'][target] = True
            elif 'now deactivated' in change:
                match = re.search('The (.+?) is now deactivated', change)
                if match:
                    target = match.group(1).strip()
                    belief['active_devices'][target] = False
        return belief

    def readout_observation(self, belief: dict, action: str='') -> str:
        action = action.strip()
        if action == '' or action == 'look around':
            return self._render_room_view(belief)
        elif action == 'inventory':
            return self._render_inventory(belief)
        elif action.startswith('look in '):
            container = action[len('look in '):].strip()
            container = self._strip_articles(container)
            return self._render_container_contents(belief, container)
        elif action.startswith('go to '):
            room = action[len('go to '):].strip()
            room = self._strip_template_tokens(room)
            room = self._strip_articles(room)
            if room in belief.get('doors', {}):
                if belief['doors'][room] == 'closed':
                    return 'The door is not open.'
                return f'You move through the door to the {room}.'
            return f'You move to the {room}.'
        elif action.startswith('open '):
            target = action[len('open '):].strip()
            target = self._strip_template_tokens(target)
            target = self._strip_articles(target)
            door_name = target
            if door_name.startswith('door to '):
                door_name = door_name[len('door to '):].strip()
            if door_name in belief.get('doors', {}):
                if belief['doors'][door_name] == 'open':
                    return f'The {door_name} is now open.'
                return f'The {door_name} is now open.'
            return f'The {target} is now open.'
        elif action.startswith('close '):
            target = action[len('close '):].strip()
            target = self._strip_template_tokens(target)
            target = self._strip_articles(target)
            return f'The {target} is now closed.'
        elif action.startswith('pick up '):
            obj = action[len('pick up '):].strip()
            obj = self._strip_template_tokens(obj)
            obj = self._strip_articles(obj)
            return f'You move the {obj} to the inventory.'
        elif action.startswith('move '):
            parts = action[len('move '):].split(' to ')
            if len(parts) == 2:
                obj, dest = parts
                obj = self._strip_template_tokens(obj)
                dest = self._strip_template_tokens(dest)
                obj = self._strip_articles(obj)
                dest = self._strip_articles(dest)
                return f'You move the {obj} to the {dest}.'
        elif action.startswith('focus on '):
            obj = action[len('focus on '):].strip()
            obj = self._strip_template_tokens(obj)
            obj = self._strip_articles(obj)
            return f'You focus on the {obj}.'
        elif action.startswith('activate '):
            device = action[len('activate '):].strip()
            device = self._strip_template_tokens(device)
            device = self._strip_articles(device)
            return f'The {device} is now activated.'
        elif action.startswith('deactivate '):
            device = action[len('deactivate '):].strip()
            device = self._strip_template_tokens(device)
            device = self._strip_articles(device)
            return f'The {device} is now deactivated.'
        elif action.startswith('wait'):
            return f"You decide to wait for {belief.get('wait_counter', 1)} iterations."
        elif action == 'task':
            if belief.get('task'):
                return f"Task description:\n{belief['task']}"
            return 'No task description available.'
        elif action.startswith('look at ') or action.startswith('examine '):
            if action.startswith('look at '):
                target = action[len('look at '):].strip()
            else:
                target = action[len('examine '):].strip()
            target = self._strip_template_tokens(target)
            target = self._strip_articles(target)
            if target in belief.get('containers', {}):
                return self._render_container_contents(belief, target)
            if target in belief.get('doors', {}):
                return f"A door to the {target} (that is {belief['doors'][target]})"
            if target in belief.get('objects', {}):
                obj_data = belief['objects'][target]
                attrs = obj_data.get('attributes', '')
                if attrs:
                    return f'a {target} ({attrs})'
                return f'a {target}'
            return f'a {target}'
        elif action.startswith('use '):
            obj, target = self._extract_use_args(action)
            obj = self._strip_articles(obj)
            target = self._strip_articles(target)
            if 'thermometer' in obj:
                return f"the thermometer measures a temperature of {belief.get('measurements', {}).get('temperature', 0)} degrees celsius"
            return f"I'm not sure how to use those two things together."
        elif action.startswith('connect '):
            comp1, comp2 = self._extract_connect_args(action)
            comp1 = self._strip_articles(comp1)
            comp2 = self._strip_articles(comp2)
            return 'Connections must specify specific points of contact on polarized electrical components (e.g. anode, cathode)'
        elif action.startswith('disconnect '):
            comp1, _ = self._extract_disconnect_args(action)
            comp1 = self._strip_articles(comp1)
            return f'{comp1} has been disconnected'
        elif action.isdigit():
            selected = belief.get('latent_variables', {}).get('selected_action', '')
            if selected:
                return self.readout_observation(belief, selected)
            return 'No known action matches that input.'
        else:
            return 'No known action matches that input.'

    def _render_room_view(self, belief: dict) -> str:
        room = belief.get('current_room', 'unknown')
        if room is None:
            room = 'unknown'
        lines = [f'This room is called the {room}. In it, you see:']
        lines.append('\tthe agent')
        lines.append('\ta substance called air')
        room_memory = belief.get('room_memory', {}).get(room, {})
        for obj_desc in room_memory.get('objects', []):
            lines.append(f'\t{obj_desc}')
        if not room_memory.get('objects'):
            for obj_desc, obj_data in belief.get('objects', {}).items():
                if obj_desc not in belief.get('inventory', []):
                    attrs = obj_data.get('attributes', '')
                    if attrs:
                        lines.append(f'\t{obj_desc} ({attrs})')
                    else:
                        lines.append(f'\t{obj_desc}')
        lines.append('You also see:')
        for door_name, door_state in belief.get('doors', {}).items():
            lines.append(f'\tA door to the {door_name} (that is {door_state})')
        return '\n'.join(lines)

    def _render_inventory(self, belief: dict) -> str:
        inventory = belief.get('inventory', [])
        if not inventory:
            return 'In your inventory, you see:\n\tnothing'
        lines = ['In your inventory, you see:']
        for item in inventory:
            lines.append(f'\t{item}')
        return '\n'.join(lines)

    def _render_container_contents(self, belief: dict, container: str) -> str:
        container_data = belief.get('containers', {}).get(container)
        if container_data:
            contents = container_data.get('contents', 'nothing')
            return f'Inside the {container} is: \n\t{contents}'
        return f'Inside the {container} is: \n\tnothing'

    def extract_valid_action_forms(self) -> dict:
        return {'look around': ['look around'], 'inventory': ['inventory'], 'task': ['task'], 'go to': ['go to <room>', 'go to LOC <room>'], 'open': ['open <target>', 'open door to <room>', 'open/close <target>'], 'close': ['close <target>'], 'look in': ['look in <container>'], 'pick up': ['pick up <object>', 'pick up OBJ <object>'], 'move': ['move <object> to <destination>'], 'focus on': ['focus on <object>', 'focus on OBJ <object>'], 'activate': ['activate <device>'], 'deactivate': ['deactivate <device>'], 'use': ['use <object>', 'use <object> on <target>'], 'wait': ['wait', 'wait1'], 'pour': ['pour <object> into <container>'], 'dunk': ['dunk <object> into <container>'], 'connect': ['connect <component1> to <component2>'], 'disconnect': ['disconnect <component>', 'disconnect <component1> from <component2>'], 'examine': ['examine <object>'], 'look at': ['look at <object>'], 'read': ['read <object>'], 'eat': ['eat <object>'], 'put down': ['put down <object>'], 'place': ['place <object> in <container>'], 'turn on': ['turn on <device>']}

    def _strip_articles(self, s: str) -> str:
        s = s.strip()
        m = re.match('^(?:a|an|the)\\s+(.+)$', s, re.IGNORECASE)
        if m:
            return m.group(1).strip()
        return s

    def _strip_template_tokens(self, s: str) -> str:
        s = re.sub('^(?:OBJ|LOC)\\s*:\\s*', '', s, flags=re.IGNORECASE)
        s = re.sub('^(?:OBJ|LOC)\\s+', '', s, flags=re.IGNORECASE)
        return s.strip()

    def _extract_arg(self, action: str, prefix: str) -> str:
        """Extract argument after prefix, strip template tokens and articles."""
        if action.startswith(prefix):
            arg = action[len(prefix):].strip()
            arg = self._strip_template_tokens(arg)
            return arg
        return ''

    def _extract_move_args(self, action: str) -> Tuple[str, str]:
        """Extract (obj, dest) from 'move X to Y'."""
        m = re.match('^move\\s+(.+?)\\s+to\\s+(.+)$', action, re.IGNORECASE)
        if m:
            obj = self._strip_template_tokens(m.group(1).strip())
            dest = self._strip_template_tokens(m.group(2).strip())
            return (obj, dest)
        return ('', '')

    def _extract_use_args(self, action: str) -> Tuple[str, str]:
        """Extract (obj, target) from 'use X on Y' or 'use X'."""
        m = re.match('^use\\s+(.+?)\\s+on\\s+(.+)$', action, re.IGNORECASE)
        if m:
            obj = self._strip_template_tokens(m.group(1).strip())
            target = self._strip_template_tokens(m.group(2).strip())
            return (obj, target)
        m = re.match('^use\\s+(.+)$', action, re.IGNORECASE)
        if m:
            obj = self._strip_template_tokens(m.group(1).strip())
            return (obj, '')
        return ('', '')

    def _extract_connect_args(self, action: str) -> Tuple[str, str]:
        """Extract (comp1, comp2) from 'connect X to Y'."""
        m = re.match('^connect\\s+(.+?)\\s+to\\s+(.+)$', action, re.IGNORECASE)
        if m:
            comp1 = self._strip_template_tokens(m.group(1).strip())
            comp2 = self._strip_template_tokens(m.group(2).strip())
            return (comp1, comp2)
        return ('', '')

    def _extract_disconnect_args(self, action: str) -> Tuple[str, str]:
        """Extract (comp1, comp2) from 'disconnect X from Y' or 'disconnect X'."""
        m = re.match('^disconnect\\s+(.+?)\\s+from\\s+(.+)$', action, re.IGNORECASE)
        if m:
            comp1 = self._strip_template_tokens(m.group(1).strip())
            comp2 = self._strip_template_tokens(m.group(2).strip())
            return (comp1, comp2)
        m = re.match('^disconnect\\s+(.+)$', action, re.IGNORECASE)
        if m:
            comp1 = self._strip_template_tokens(m.group(1).strip())
            return (comp1, '')
        return ('', '')

    def _extract_pour_args(self, action: str) -> Tuple[str, str]:
        """Extract (obj, container) from 'pour X into Y'."""
        m = re.match('^pour\\s+(.+?)\\s+into\\s+(.+)$', action, re.IGNORECASE)
        if m:
            obj = self._strip_template_tokens(m.group(1).strip())
            container = self._strip_template_tokens(m.group(2).strip())
            return (obj, container)
        return ('', '')

    def _extract_dunk_args(self, action: str) -> Tuple[str, str]:
        """Extract (obj, container) from 'dunk X into Y'."""
        m = re.match('^dunk\\s+(.+?)\\s+into\\s+(.+)$', action, re.IGNORECASE)
        if m:
            obj = self._strip_template_tokens(m.group(1).strip())
            container = self._strip_template_tokens(m.group(2).strip())
            return (obj, container)
        return ('', '')

    def _extract_place_args(self, action: str) -> Tuple[str, str]:
        """Extract (obj, container) from 'place X in Y'."""
        m = re.match('^place\\s+(.+?)\\s+in\\s+(.+)$', action, re.IGNORECASE)
        if m:
            obj = self._strip_template_tokens(m.group(1).strip())
            container = self._strip_template_tokens(m.group(2).strip())
            return (obj, container)
        return ('', '')

    def _apply_go_to(self, belief: dict, action: str) -> dict:
        target = self._extract_arg(action, 'go to ')
        target = self._strip_articles(target)
        if not target:
            return belief
        if belief.get('current_room') and target in belief.get('doors', {}):
            if belief['doors'][target] == 'closed':
                belief['doors'][target] = 'open'
        belief['current_room'] = target
        belief['room_memory'].setdefault(target, {'objects': [], 'doors': []})
        return belief

    def _apply_open(self, belief: dict, action: str) -> dict:
        if action.startswith('open/close '):
            target = self._extract_arg(action, 'open/close ')
        elif action.startswith('open '):
            target = self._extract_arg(action, 'open ')
        else:
            return belief
        target = self._strip_articles(target)
        if not target:
            return belief
        door_name = target
        if door_name.startswith('door to '):
            door_name = door_name[len('door to '):].strip()
        if door_name in belief.get('doors', {}):
            belief['doors'][door_name] = 'open'
        if target in belief.get('containers', {}):
            belief['containers'][target]['state'] = 'open'
        return belief

    def _apply_close(self, belief: dict, action: str) -> dict:
        target = self._extract_arg(action, 'close ')
        target = self._strip_articles(target)
        if not target:
            return belief
        door_name = target
        if door_name.startswith('door to '):
            door_name = door_name[len('door to '):].strip()
        if door_name in belief.get('doors', {}):
            belief['doors'][door_name] = 'closed'
        if target in belief.get('containers', {}):
            belief['containers'][target]['state'] = 'closed'
        return belief

    def _apply_look_around(self, belief: dict, action: str) -> dict:
        return belief

    def _apply_look_at(self, belief: dict, action: str) -> dict:
        target = self._extract_arg(action, 'look at ')
        target = self._strip_articles(target)
        if not target:
            return belief
        return belief

    def _apply_examine(self, belief: dict, action: str) -> dict:
        target = self._extract_arg(action, 'examine ')
        target = self._strip_articles(target)
        if not target:
            return belief
        return belief

    def _apply_look_in(self, belief: dict, action: str) -> dict:
        target = self._extract_arg(action, 'look in ')
        target = self._strip_articles(target)
        if not target:
            return belief
        if target in belief.get('containers', {}):
            belief['containers'][target]['state'] = 'open'
        return belief

    def _apply_pick_up(self, belief: dict, action: str) -> dict:
        target = self._extract_arg(action, 'pick up ')
        target = self._strip_articles(target)
        if not target:
            return belief
        if target in belief.get('inventory', []):
            return belief
        room = belief.get('current_room')
        if room and room in belief.get('room_memory', {}):
            room_objs = belief['room_memory'][room].get('objects', [])
            if target in room_objs:
                belief['room_memory'][room]['objects'].remove(target)
        for container_name, container_data in belief.get('containers', {}).items():
            contents = container_data.get('contents', '')
            if target in contents:
                items = [x.strip() for x in contents.split(',') if x.strip()]
                items = [x for x in items if x != target]
                container_data['contents'] = ', '.join(items)
        belief['inventory'].append(target)
        return belief

    def _apply_put_down(self, belief: dict, action: str) -> dict:
        target = self._extract_arg(action, 'put down ')
        target = self._strip_articles(target)
        if not target:
            return belief
        if target in belief.get('inventory', []):
            belief['inventory'].remove(target)
            room = belief.get('current_room')
            if room:
                belief['room_memory'].setdefault(room, {'objects': [], 'doors': []})
                belief['room_memory'][room]['objects'].append(target)
        return belief

    def _apply_place(self, belief: dict, action: str) -> dict:
        obj, container = self._extract_place_args(action)
        obj = self._strip_articles(obj)
        container = self._strip_articles(container)
        if not obj or not container:
            return belief
        if obj in belief.get('inventory', []):
            belief['inventory'].remove(obj)
            if container in belief.get('containers', {}):
                contents = belief['containers'][container].get('contents', '')
                if contents and contents != 'nothing':
                    belief['containers'][container]['contents'] = contents + ', ' + obj
                else:
                    belief['containers'][container]['contents'] = obj
            else:
                room = belief.get('current_room')
                if room:
                    belief['room_memory'].setdefault(room, {'objects': [], 'doors': []})
                    belief['room_memory'][room]['objects'].append(obj)
        return belief

    def _apply_move(self, belief: dict, action: str) -> dict:
        obj, dest = self._extract_move_args(action)
        obj = self._strip_articles(obj)
        dest = self._strip_articles(dest)
        if not obj or not dest:
            return belief
        if obj in belief.get('inventory', []):
            belief['inventory'].remove(obj)
        room = belief.get('current_room')
        if room and room in belief.get('room_memory', {}):
            room_objs = belief['room_memory'][room].get('objects', [])
            if obj in room_objs:
                belief['room_memory'][room]['objects'].remove(obj)
        for container_name, container_data in belief.get('containers', {}).items():
            contents = container_data.get('contents', '')
            if obj in contents:
                items = [x.strip() for x in contents.split(',') if x.strip()]
                items = [x for x in items if x != obj]
                container_data['contents'] = ', '.join(items)
        if dest in belief.get('containers', {}):
            contents = belief['containers'][dest].get('contents', '')
            if contents and contents != 'nothing':
                belief['containers'][dest]['contents'] = contents + ', ' + obj
            else:
                belief['containers'][dest]['contents'] = obj
        else:
            belief['room_memory'].setdefault(dest, {'objects': [], 'doors': []})
            belief['room_memory'][dest]['objects'].append(obj)
        return belief

    def _apply_use(self, belief: dict, action: str) -> dict:
        obj, target = self._extract_use_args(action)
        obj = self._strip_articles(obj)
        target = self._strip_articles(target)
        if not obj:
            return belief
        if 'thermometer' in obj:
            if target:
                belief['measurements']['device'] = obj
                belief['measurements']['target'] = target
        return belief

    def _apply_activate(self, belief: dict, action: str) -> dict:
        target = self._extract_arg(action, 'activate ')
        target = self._strip_articles(target)
        if not target:
            return belief
        belief['active_devices'][target] = True
        return belief

    def _apply_deactivate(self, belief: dict, action: str) -> dict:
        target = self._extract_arg(action, 'deactivate ')
        target = self._strip_articles(target)
        if not target:
            return belief
        belief['active_devices'][target] = False
        return belief

    def _apply_connect(self, belief: dict, action: str) -> dict:
        comp1, comp2 = self._extract_connect_args(action)
        comp1 = self._strip_articles(comp1)
        comp2 = self._strip_articles(comp2)
        if not comp1 or not comp2:
            return belief
        connection = f'{comp1} to {comp2}'
        if connection not in belief.get('connections', []):
            belief['connections'].append(connection)
        return belief

    def _apply_disconnect(self, belief: dict, action: str) -> dict:
        comp1, comp2 = self._extract_disconnect_args(action)
        comp1 = self._strip_articles(comp1)
        comp2 = self._strip_articles(comp2)
        if not comp1:
            return belief
        belief['connections'] = [c for c in belief.get('connections', []) if comp1 not in c]
        return belief

    def _apply_inventory(self, belief: dict, action: str) -> dict:
        return belief

    def _apply_task(self, belief: dict, action: str) -> dict:
        return belief

    def _apply_wait(self, belief: dict, action: str) -> dict:
        if action == 'wait1':
            belief['wait_counter'] = 1
        else:
            belief['wait_counter'] = 10
        return belief

    def _apply_eat(self, belief: dict, action: str) -> dict:
        target = self._extract_arg(action, 'eat ')
        target = self._strip_articles(target)
        if not target:
            return belief
        if target in belief.get('inventory', []):
            belief['inventory'].remove(target)
        return belief

    def _apply_read(self, belief: dict, action: str) -> dict:
        return belief

    def _apply_pour(self, belief: dict, action: str) -> dict:
        obj, container = self._extract_pour_args(action)
        obj = self._strip_articles(obj)
        container = self._strip_articles(container)
        if not obj or not container:
            return belief
        if obj in belief.get('inventory', []):
            belief['inventory'].remove(obj)
        if container in belief.get('containers', {}):
            contents = belief['containers'][container].get('contents', '')
            if contents and contents != 'nothing':
                belief['containers'][container]['contents'] = contents + ', ' + obj
            else:
                belief['containers'][container]['contents'] = obj
        return belief

    def _apply_dunk(self, belief: dict, action: str) -> dict:
        obj, container = self._extract_dunk_args(action)
        obj = self._strip_articles(obj)
        container = self._strip_articles(container)
        if not obj or not container:
            return belief
        if obj in belief.get('inventory', []):
            belief['inventory'].remove(obj)
        if container in belief.get('containers', {}):
            contents = belief['containers'][container].get('contents', '')
            if contents and contents != 'nothing':
                belief['containers'][container]['contents'] = contents + ', ' + obj
            else:
                belief['containers'][container]['contents'] = obj
        return belief

    def _apply_turn_on(self, belief: dict, action: str) -> dict:
        target = self._extract_arg(action, 'turn on ')
        target = self._strip_articles(target)
        if not target:
            return belief
        belief['active_devices'][target] = True
        return belief

    def _apply_focus(self, belief: dict, action: str) -> dict:
        if action.startswith('focus on '):
            target = self._extract_arg(action, 'focus on ')
        elif action.startswith('focus '):
            target = self._extract_arg(action, 'focus ')
        else:
            return belief
        target = self._strip_articles(target)
        if not target:
            return belief
        belief['latent_variables']['focus_target'] = target
        return belief

    def _apply_numeric(self, belief: dict, action: str) -> dict:
        return belief

    def _apply_unknown(self, belief: dict, action: str) -> dict:
        return belief

    def predict_belief(self, belief: dict, action: str) -> dict:
        next_belief = copy.deepcopy(belief)
        action = action.strip()
        if action == '':
            return next_belief
        if action.isdigit():
            next_belief['latent_variables']['numeric_choice'] = action
            return next_belief
        if action == 'look around':
            return self._apply_look_around(next_belief, action)
        elif action == 'inventory':
            return self._apply_inventory(next_belief, action)
        elif action == 'task':
            return self._apply_task(next_belief, action)
        elif action.startswith('go to '):
            target = self._extract_arg(action, 'go to ')
            target = self._strip_articles(target)
            if target and target in belief.get('doors', {}):
                if belief['doors'][target] == 'closed':
                    return next_belief
            return self._apply_go_to(next_belief, action)
        elif action.startswith('open/close '):
            return self._apply_open(next_belief, action)
        elif action.startswith('open '):
            return self._apply_open(next_belief, action)
        elif action.startswith('close '):
            return self._apply_close(next_belief, action)
        elif action.startswith('look in '):
            return self._apply_look_in(next_belief, action)
        elif action.startswith('look at '):
            return self._apply_look_at(next_belief, action)
        elif action.startswith('examine '):
            return self._apply_examine(next_belief, action)
        elif action.startswith('pick up '):
            return self._apply_pick_up(next_belief, action)
        elif action.startswith('put down '):
            return self._apply_put_down(next_belief, action)
        elif action.startswith('place '):
            return self._apply_place(next_belief, action)
        elif action.startswith('move '):
            return self._apply_move(next_belief, action)
        elif action.startswith('use '):
            return self._apply_use(next_belief, action)
        elif action.startswith('activate '):
            return self._apply_activate(next_belief, action)
        elif action.startswith('deactivate '):
            return self._apply_deactivate(next_belief, action)
        elif action.startswith('de/activate '):
            return self._apply_deactivate(next_belief, action)
        elif action.startswith('connect '):
            return self._apply_connect(next_belief, action)
        elif action.startswith('disconnect '):
            return self._apply_disconnect(next_belief, action)
        elif action.startswith('wait'):
            return self._apply_wait(next_belief, action)
        elif action.startswith('eat '):
            return self._apply_eat(next_belief, action)
        elif action.startswith('read '):
            return self._apply_read(next_belief, action)
        elif action.startswith('pour '):
            return self._apply_pour(next_belief, action)
        elif action.startswith('dunk '):
            return self._apply_dunk(next_belief, action)
        elif action.startswith('turn on '):
            return self._apply_turn_on(next_belief, action)
        elif action.startswith('focus on '):
            return self._apply_focus(next_belief, action)
        elif action.startswith('focus '):
            return self._apply_focus(next_belief, action)
        else:
            return self._apply_unknown(next_belief, action)

    def check_precondition(self, belief: dict, action: str) -> tuple:
        action = action.strip()
        if action == '':
            return (True, '')
        if action.startswith('put down '):
            target = self._extract_arg(action, 'put down ')
            target = self._strip_articles(target)
            if target and target not in belief.get('inventory', []):
                if target in belief.get('known_entities', []):
                    return (False, f'{target} is not in inventory')
                return (True, '')
        if action.startswith('place '):
            obj, _ = self._extract_place_args(action)
            obj = self._strip_articles(obj)
            if obj and obj not in belief.get('inventory', []):
                if obj in belief.get('known_entities', []):
                    return (False, f'{obj} is not in inventory')
                return (True, '')
        return (True, '')