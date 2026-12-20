# Adapted end-of-text checks from Imagination Studio wordcheck.py (Apache-2.0).
"""Transcript checks are evidence about words, not a voice-identity/emotion score."""
import difflib
import re
import unicodedata


def normalize(text):
    return ''.join(c for c in unicodedata.normalize('NFKC',text).casefold() if c.isalnum())


def ending_issue(expected, transcript):
    """Check normalized Korean endings without assuming word timestamps.
    Adapted from Imagination Studio wordcheck.check_words. Ignore punctuation,
    spacing and small ASR substitutions. Never cut the original recording.
    """
    a, b = normalize(expected), normalize(transcript)
    if a == b or not re.search('[가-힣]', a):
        return None
    extra = len(b) - len(a)
    if extra >= 3 and b.startswith(a):
        tail = b[len(a):]
        if a.endswith(tail) or any(a.endswith(tail[:n]) and tail == tail[:n]*(extra//n)
                                   for n in range(3, min(len(a), extra//2)+1) if extra%n == 0):
            return 'repeated_ending'
    if b and a.startswith(b) and (a[len(b):] in ('니다','세요','해요','어요','아요') or
                                  (extra <= -3 and re.fullmatch('[가-힣]+', a[len(b):]))):
        return 'missing_ending'
    return None


def coverage(expected, transcript):
    a,b=normalize(expected),normalize(transcript)
    row=list(range(len(b)+1))
    for i,c in enumerate(a,1):
        out=[i]
        for j,d in enumerate(b,1):out.append(min(out[-1]+1,row[j]+1,row[j-1]+int(c!=d)))
        row=out
    cer=row[-1]/max(1,len(a));matched=set()
    for block in difflib.SequenceMatcher(None,a,b,autojunk=False).get_matching_blocks():matched.update(range(block.a,block.a+block.size))
    clauses=[];offset=0
    for piece in re.split(r'[.!?。！？]+\s*|\n+',expected):
        part=normalize(piece)
        if not part:continue
        fraction=sum(i in matched for i in range(offset,offset+len(part)))/len(part)
        clauses.append({'text':piece.strip(),'coverage':fraction,'characters':len(part)});offset+=len(part)
    missing=any(x['characters']>=4 and x['coverage']<.5 for x in clauses)
    issue = ending_issue(expected, transcript)
    return {'ending_issue':issue,'expected':expected,'transcript':transcript,'character_error_rate':cer,'exact':a==b,
            'clauses':clauses,'passed':bool(a) and cer<=.25 and not missing and not issue,
            'interpretation':'ASR comparison; discrepancies may be recognition errors, not proven omissions.'}
