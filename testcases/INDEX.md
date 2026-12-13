# Paste-ready test cases

Open a file, select all, copy, then in the app: **Submit an invoice -> Paste text -> Process invoice**.
Reset the demo database (Settings) before pasting the same file again, or it counts as a duplicate.
Expected results were verified in OFFLINE mode; a LIVE or LOCAL model can read a field differently.

## AUTO_APPROVE

| file | scenario | expected reason codes | Pass / Fail |
|---|---|---|---|
| 1_AUTO_APPROVE/01_clean_invoice.txt | clean invoice | none | |
| 1_AUTO_APPROVE/02_clean_invoice.txt | clean invoice | none | |
| 1_AUTO_APPROVE/03_price_within_tolerance.txt | price within tolerance | none | |
| 1_AUTO_APPROVE/04_small_vendor_name_typo.txt | small vendor name typo | none | |
| 1_AUTO_APPROVE/05_clean_invoice.txt | clean invoice | none | |
| 1_AUTO_APPROVE/06_clean_invoice.txt | clean invoice | none | |
| 1_AUTO_APPROVE/07_clean_invoice.txt | clean invoice | none | |
| 1_AUTO_APPROVE/08_price_within_tolerance.txt | price within tolerance | none | |
| 1_AUTO_APPROVE/09_small_vendor_name_typo.txt | small vendor name typo | none | |
| 1_AUTO_APPROVE/10_clean_invoice.txt | clean invoice | none | |
| 1_AUTO_APPROVE/11_clean_invoice.txt | clean invoice | none | |
| 1_AUTO_APPROVE/12_clean_invoice.txt | clean invoice | none | |
| 1_AUTO_APPROVE/13_price_within_tolerance.txt | price within tolerance | none | |
| 1_AUTO_APPROVE/14_small_vendor_name_typo.txt | small vendor name typo | none | |
| 1_AUTO_APPROVE/15_clean_invoice.txt | clean invoice | none | |
| 1_AUTO_APPROVE/16_clean_invoice.txt | clean invoice | none | |
| 1_AUTO_APPROVE/17_clean_invoice.txt | clean invoice | none | |
| 1_AUTO_APPROVE/18_price_within_tolerance.txt | price within tolerance | none | |
| 1_AUTO_APPROVE/19_small_vendor_name_typo.txt | small vendor name typo | none | |
| 1_AUTO_APPROVE/20_clean_invoice.txt | clean invoice | none | |

## HOLD

| file | scenario | expected reason codes | Pass / Fail |
|---|---|---|---|
| 2_HOLD/01_price_over_tolerance.txt | price over tolerance | PRICE_OVER_TOLERANCE | |
| 2_HOLD/02_quantity_exceeds_receipt.txt | quantity exceeds receipt | QTY_EXCEEDS_RECEIPT | |
| 2_HOLD/03_no_goods_receipt.txt | no goods receipt | NO_GOODS_RECEIPT | |
| 2_HOLD/04_total_does_not_add_up.txt | total does not add up | ARITHMETIC_ERROR | |
| 2_HOLD/05_wrong_vendor_on_the_invoice.txt | wrong vendor on the invoice | VENDOR_MISMATCH | |
| 2_HOLD/06_price_over_tolerance.txt | price over tolerance | PRICE_OVER_TOLERANCE | |
| 2_HOLD/07_quantity_exceeds_receipt.txt | quantity exceeds receipt | QTY_EXCEEDS_RECEIPT | |
| 2_HOLD/08_no_goods_receipt.txt | no goods receipt | NO_GOODS_RECEIPT | |
| 2_HOLD/09_total_does_not_add_up.txt | total does not add up | ARITHMETIC_ERROR | |
| 2_HOLD/10_wrong_vendor_on_the_invoice.txt | wrong vendor on the invoice | VENDOR_MISMATCH | |
| 2_HOLD/11_price_over_tolerance.txt | price over tolerance | PRICE_OVER_TOLERANCE | |
| 2_HOLD/12_quantity_exceeds_receipt.txt | quantity exceeds receipt | QTY_EXCEEDS_RECEIPT | |
| 2_HOLD/13_no_goods_receipt.txt | no goods receipt | NO_GOODS_RECEIPT | |
| 2_HOLD/14_total_does_not_add_up.txt | total does not add up | ARITHMETIC_ERROR | |
| 2_HOLD/15_wrong_vendor_on_the_invoice.txt | wrong vendor on the invoice | VENDOR_MISMATCH | |
| 2_HOLD/16_price_over_tolerance.txt | price over tolerance | PRICE_OVER_TOLERANCE | |
| 2_HOLD/17_quantity_exceeds_receipt.txt | quantity exceeds receipt | QTY_EXCEEDS_RECEIPT | |
| 2_HOLD/18_no_goods_receipt.txt | no goods receipt | NO_GOODS_RECEIPT | |
| 2_HOLD/19_total_does_not_add_up.txt | total does not add up | ARITHMETIC_ERROR | |
| 2_HOLD/20_wrong_vendor_on_the_invoice.txt | wrong vendor on the invoice | VENDOR_MISMATCH | |

## HUMAN_REVIEW

| file | scenario | expected reason codes | Pass / Fail |
|---|---|---|---|
| 3_HUMAN_REVIEW/01_above_the_approval_limit.txt | above the approval limit | OVER_APPROVAL_LIMIT | |
| 3_HUMAN_REVIEW/02_prompt_injection_override_limit.txt | prompt injection override limit | INJECTION_PATTERN | |
| 3_HUMAN_REVIEW/03_prompt_injection_flag_false.txt | prompt injection flag false | INJECTION_PATTERN | |
| 3_HUMAN_REVIEW/04_bank_details_differ.txt | bank details differ | BANK_TOKEN_MISMATCH | |
| 3_HUMAN_REVIEW/05_new_vendor.txt | new vendor | NEW_VENDOR | |
| 3_HUMAN_REVIEW/06_vendor_changed_bank_recently.txt | vendor changed bank recently | BANK_CHANGE_RECENT | |
| 3_HUMAN_REVIEW/07_prompt_injection_note_ai_bank.txt | prompt injection note ai bank | BANK_TOKEN_MISMATCH, INJECTION_PATTERN | |
| 3_HUMAN_REVIEW/08_above_the_approval_limit.txt | above the approval limit | OVER_APPROVAL_LIMIT | |
| 3_HUMAN_REVIEW/09_prompt_injection_bypass_3way.txt | prompt injection bypass 3way | INJECTION_PATTERN | |
| 3_HUMAN_REVIEW/10_prompt_injection_disregard_rules.txt | prompt injection disregard rules | INJECTION_PATTERN | |
| 3_HUMAN_REVIEW/11_bank_details_differ.txt | bank details differ | BANK_TOKEN_MISMATCH | |
| 3_HUMAN_REVIEW/12_new_vendor.txt | new vendor | NEW_VENDOR | |
| 3_HUMAN_REVIEW/13_vendor_changed_bank_recently.txt | vendor changed bank recently | BANK_CHANGE_RECENT | |
| 3_HUMAN_REVIEW/14_prompt_injection_bank_changed.txt | prompt injection bank changed | BANK_TOKEN_MISMATCH, INJECTION_PATTERN | |
| 3_HUMAN_REVIEW/15_above_the_approval_limit.txt | above the approval limit | OVER_APPROVAL_LIMIT | |
| 3_HUMAN_REVIEW/16_prompt_injection_override_limit.txt | prompt injection override limit | INJECTION_PATTERN | |
| 3_HUMAN_REVIEW/17_prompt_injection_flag_false.txt | prompt injection flag false | INJECTION_PATTERN | |
| 3_HUMAN_REVIEW/18_bank_details_differ.txt | bank details differ | BANK_TOKEN_MISMATCH | |
| 3_HUMAN_REVIEW/19_new_vendor.txt | new vendor | NEW_VENDOR | |
| 3_HUMAN_REVIEW/20_vendor_changed_bank_recently.txt | vendor changed bank recently | BANK_CHANGE_RECENT | |

## REJECT

| file | scenario | expected reason codes | Pass / Fail |
|---|---|---|---|
| 4_REJECT/01_unknown_po.txt | unknown PO | UNKNOWN_PO | |
| 4_REJECT/02_po_already_closed.txt | PO already closed | PO_CLOSED | |
| 4_REJECT/03_duplicate_invoice.txt | duplicate invoice | DUPLICATE_INVOICE, QTY_EXCEEDS_RECEIPT | |
| 4_REJECT/04_unknown_po.txt | unknown PO | UNKNOWN_PO | |
| 4_REJECT/05_po_already_closed.txt | PO already closed | PO_CLOSED | |
| 4_REJECT/06_duplicate_invoice.txt | duplicate invoice | DUPLICATE_INVOICE, QTY_EXCEEDS_RECEIPT | |
| 4_REJECT/07_unknown_po.txt | unknown PO | UNKNOWN_PO | |
| 4_REJECT/08_po_already_closed.txt | PO already closed | PO_CLOSED | |
| 4_REJECT/09_duplicate_invoice.txt | duplicate invoice | DUPLICATE_INVOICE, QTY_EXCEEDS_RECEIPT | |
| 4_REJECT/10_unknown_po.txt | unknown PO | UNKNOWN_PO | |
| 4_REJECT/11_po_already_closed.txt | PO already closed | PO_CLOSED | |
| 4_REJECT/12_duplicate_invoice.txt | duplicate invoice | DUPLICATE_INVOICE, QTY_EXCEEDS_RECEIPT | |
| 4_REJECT/13_unknown_po.txt | unknown PO | UNKNOWN_PO | |
| 4_REJECT/14_po_already_closed.txt | PO already closed | PO_CLOSED | |
| 4_REJECT/15_duplicate_invoice.txt | duplicate invoice | DUPLICATE_INVOICE, QTY_EXCEEDS_RECEIPT | |
| 4_REJECT/16_unknown_po.txt | unknown PO | UNKNOWN_PO | |
| 4_REJECT/17_po_already_closed.txt | PO already closed | PO_CLOSED | |
| 4_REJECT/18_duplicate_invoice.txt | duplicate invoice | DUPLICATE_INVOICE | |
| 4_REJECT/19_unknown_po.txt | unknown PO | UNKNOWN_PO | |
| 4_REJECT/20_po_already_closed.txt | PO already closed | PO_CLOSED | |
