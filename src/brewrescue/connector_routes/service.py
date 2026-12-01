from collections import Counter
from dataclasses import replace
import math

from ..model import ContractError, mapping
from .connector_routes_rules import check, settings


def validate(body):
    return settings(mapping(body.get('operation', {}), 'operation'))


def assess(snapshot, request, entries, route, verdict=None):
    limits = validate(snapshot.policy)
    accepted, reasons = [], Counter()
    for prior in entries:
        try:
            outcome = check(prior.row, request, limits, route, verdict)
        except ContractError:
            reasons['INVALID_OPERATION_FIELDS'] += 1
            continue
        if outcome.denial:
            reasons[outcome.denial] += 1
        else:
            if not math.isfinite(outcome.multiplier) or not 0 <= outcome.multiplier <= 3:
                raise ContractError('INVALID_DOMAIN_WEIGHT')
            details = ({'type':'operator_check',**outcome.details},) if outcome.details else ()
            accepted.append(replace(prior, signal=prior.signal*outcome.multiplier,
                                    evidence=(*prior.evidence,*details)))
    return accepted, dict(reasons)
