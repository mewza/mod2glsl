#!/usr/bin/env python3
"""st_header.py — THE header every Shadertoy import JSON we write carries (user 2026-11-10: "always save it that way", "make sure mod2glsl
and mid2glsl do the same when exporting json"). A new shader: id "-1", date "0", nobody's username, unpublished, no preview, no likes.
An export of a saved shader carries its real id (and a published one usePreview 1): imported into shadertoy.com/new it loads, but Save
fails with "The shader could not be saved because its id is missing or invalid". mod_player.py and mid2glsl.py inline the same dict
(_ST_FRESH_INFO); keep the three in step. Library: fresh(J, name=None, description=None, tags=None) -> J. CLI: st_header.py IN OUT."""
import json, sys

FRESH = {"id": "-1", "date": "0", "viewed": 0, "username": "", "likes": 0, "published": 0, "usePreview": 0,
         "hasliked": 0, "parentid": "", "parentname": ""}

def fresh(J, name=None, description=None, tags=None):
    info = J.setdefault('info', {})
    info.update(FRESH)
    if name is not None: info['name'] = name
    if description is not None: info['description'] = description
    if tags is not None: info['tags'] = list(tags)
    info.setdefault('name', 'shader'); info.setdefault('description', info['name'])
    info.setdefault('tags', []); info.setdefault('flags', 0)
    ORDER = ["id", "date", "viewed", "name", "username", "description", "likes", "published", "flags", "usePreview", "tags", "hasliked",
             "parentid", "parentname"]                       # Shadertoy's own export order (the files that saved were in it)
    J['info'] = {**{k: info[k] for k in ORDER if k in info}, **{k: v for k, v in info.items() if k not in ORDER}}
    return J

if __name__ == '__main__':
    J = json.load(open(sys.argv[1], encoding='utf-8'))
    fresh(J)
    json.dump(J, open(sys.argv[2], 'w', encoding='utf-8'), ensure_ascii=False)
    print('wrote', sys.argv[2], json.dumps(J['info'])[:200])
