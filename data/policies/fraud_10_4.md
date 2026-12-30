# Policy: Visa 10.4 Card-Absent Fraud (Simplified v1)

- **Dispute type**: `fraud`
- **Reason code**: `10.4` (Other Fraud - Card-Absent Environment)
- **Required checks**:
  - Dispute response deadline (`respond_by`) must not have passed.
  - Transaction billing descriptor must match a registered merchant descriptor.
- **Bonus signal (Simplified CE 3.0)**:
  - At least 2 earlier undisputed transactions on the same payment credential hash, settled 120 to 365 days before the dispute `opened_at` date.
  - Each qualifying transaction must match the disputed transaction on `device_id` OR `ip`, PLUS at least one additional distinct identifier from: `customer_id`, `ip`, `shipping_address`, `device_id`.
  - Uses the merchant's own transaction history only. This is a simplified version of Visa's Compelling Evidence 3.0 rule.
- **Submission note**: This tool prepares drafts for human review only and never submits to a bank or card network.
