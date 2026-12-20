export const CATEGORY_GUIDE = [
  {
    num: "01",
    name: "Governing Law",
    definition: "Specifies which state, country, or jurisdiction's legal system applies when interpreting the agreement or resolving disputes.",
    example: "\"This Agreement shall be governed by and construed in accordance with the laws of the State of Delaware.\"",
    whatReviewersCheck: "Confirm whether the jurisdiction is neutral or familiar, and watch for contracts missing a Governing Law clause entirely (Rule R2).",
    relatedRules: ["R2"],
  },
  {
    num: "02",
    name: "Anti-Assignment",
    definition: "Limits or prohibits either party from assigning, delegating, or transferring rights and obligations under the contract without prior consent.",
    example: "\"Neither party may assign or transfer this Agreement without the prior written consent of the other party.\"",
    whatReviewersCheck: "Verify whether exceptions exist for mergers, acquisitions, or affiliate transfers (Rule R6).",
    relatedRules: ["R6"],
  },
  {
    num: "03",
    name: "Cap On Liability",
    definition: "Limits the maximum monetary amount a party can be required to pay for claims arising out of the agreement (often tied to recent fees paid).",
    example: "\"Aggregate liability shall not exceed the total fees actually paid during the preceding twelve (12) months.\"",
    whatReviewersCheck: "Check the exact cap formula (e.g., 12 months of fees paid) and which claim types are excluded from the cap.",
    relatedRules: ["R3"],
  },
  {
    num: "04",
    name: "Uncapped Liability",
    definition: "Leaves one or both parties exposed to unlimited financial liability for specified obligations, indemnities, or breaches.",
    example: "\"Nothing in this Agreement shall limit either party's liability for confidentiality breaches or indemnification.\"",
    whatReviewersCheck: "Check whether an uncapped liability clause appears without any Cap On Liability elsewhere in the contract (Rule R3).",
    relatedRules: ["R3"],
  },
  {
    num: "05",
    name: "Termination For Convenience",
    definition: "Allows a party to end the contract early without needing to prove a breach or cause.",
    example: "\"Either party may terminate this Agreement without cause upon thirty (30) days' prior written notice.\"",
    whatReviewersCheck: "Look for a clear advance notice period (Rule R1) and check if the notice window is shorter than 30 days (Rule R9).",
    relatedRules: ["R1", "R9"],
  },
  {
    num: "06",
    name: "Renewal Term",
    definition: "Describes whether and how the contract automatically or optionally extends after the initial term ends.",
    example: "\"This Agreement shall automatically renew for successive one (1) year periods unless terminated.\"",
    whatReviewersCheck: "Verify renewal length and ensure a matching opt-out notice window exists so renewal is not unintended (Rule R4).",
    relatedRules: ["R4"],
  },
  {
    num: "07",
    name: "Notice Period To Terminate Renewal",
    definition: "States how far in advance a party must give written notice to prevent an automatic renewal from taking effect.",
    example: "\"Either party may prevent renewal by giving written notice at least sixty (60) days before the end of the current term.\"",
    whatReviewersCheck: "Record the exact notice deadline (e.g., 30, 60, or 90 days before renewal) to avoid missing the opt-out window.",
    relatedRules: ["R4"],
  },
  {
    num: "08",
    name: "Non-Compete",
    definition: "Restricts a party from competing in the same market, product line, or geographic territory during or after the contract term.",
    example: "\"Distributor shall not manufacture, market, or sell any competing products in the Territory during the Term.\"",
    whatReviewersCheck: "Review geographic scope, duration, and whether it is stacked alongside an Exclusivity clause (Rules R5 & R10).",
    relatedRules: ["R5", "R10"],
  },
  {
    num: "09",
    name: "Exclusivity",
    definition: "Commits a party to buy, sell, or work exclusively with the counterparty for defined products, services, or territories.",
    example: "\"Company grants Distributor the sole and exclusive right to distribute the Products within the Territory.\"",
    whatReviewersCheck: "Confirm minimum performance obligations, carve-outs, and whether it overlaps with a Non-Compete (Rules R7 & R10).",
    relatedRules: ["R7", "R10"],
  },
  {
    num: "10",
    name: "Audit Rights",
    definition: "Grants a party the right to inspect the other party's books, records, systems, or compliance during or after the term.",
    example: "\"Company may, upon reasonable prior written notice, inspect and audit Distributor's books and records.\"",
    whatReviewersCheck: "Check audit frequency limits, advance notice requirements, confidentiality protections, and who pays audit costs (Rule R8).",
    relatedRules: ["R8"],
  },
];

export const CATEGORY_DESCRIPTIONS = Object.fromEntries(
  CATEGORY_GUIDE.map((item) => [item.name, item.definition])
);

export const RULE_META = {
  R1: {
    title: "Termination Without Notice Period",
    severity: "review",
    pass: 1,
    condition: "Termination For Convenience present AND no termination notice period extracted",
    plainWhy: "The contract allows ending the agreement without cause, but no required advance notice period was detected.",
  },
  R2: {
    title: "No Governing Law Specified",
    severity: "review",
    pass: 1,
    condition: "No Governing Law clause detected anywhere in the contract (absence rule)",
    plainWhy: "No clause specifying which jurisdiction's laws govern this agreement was identified.",
  },
  R3: {
    title: "Uncapped Liability Without Cap",
    severity: "review",
    pass: 1,
    condition: "Uncapped Liability present AND no Cap On Liability detected",
    plainWhy: "An uncapped liability clause was detected without a corresponding liability cap clause.",
  },
  R4: {
    title: "Auto-Renewal Without Opt-Out Notice",
    severity: "review",
    pass: 1,
    condition: "Renewal Term present AND no renewal opt-out notice clause or notice days extracted",
    plainWhy: "A renewal term was found, but no opt-out notice clause or renewal notice window was detected.",
  },
  R5: {
    title: "Non-Compete Restriction",
    severity: "info",
    pass: 1,
    condition: "Non-Compete clause detected",
    plainWhy: "This contract contains a non-compete clause restricting competing business activity.",
  },
  R6: {
    title: "Assignment Restriction",
    severity: "info",
    pass: 1,
    condition: "Anti-Assignment clause detected",
    plainWhy: "Transferring or assigning this agreement to a third party is restricted.",
  },
  R7: {
    title: "Exclusivity Commitment",
    severity: "info",
    pass: 1,
    condition: "Exclusivity clause detected",
    plainWhy: "This contract includes an exclusivity obligation limiting work with other providers or partners.",
  },
  R8: {
    title: "Audit Rights Obligation",
    severity: "info",
    pass: 1,
    condition: "Audit Rights clause detected",
    plainWhy: "One party is granted the right to inspect or audit records and compliance.",
  },
  R9: {
    title: "Short Termination Notice (< 30 Days)",
    severity: "review",
    pass: 1,
    condition: "Termination For Convenience present AND shortest extracted notice < 30 days",
    plainWhy: "Termination for convenience is permitted with less than 30 days' advance notice.",
  },
  R10: {
    title: "Combined Non-Compete & Exclusivity",
    severity: "review",
    pass: 2,
    condition: "Both R5 (Non-Compete) AND R7 (Exclusivity) fired in Pass 1 (chained rule)",
    plainWhy: "Both a non-compete restriction and an exclusivity commitment appear together in this contract.",
  },
};

export const EXAMPLE_CLAUSES = [
  {
    label: "Governing Law",
    text: "This Agreement shall be governed by and construed in accordance with the laws of the State of Delaware, without regard to its conflict of laws principles.",
  },
  {
    label: "Termination (15 Days)",
    text: "Either party may terminate this Agreement for convenience without cause upon fifteen (15) days prior written notice to the other party.",
  },
  {
    label: "Anti-Assignment",
    text: "Neither party may assign or transfer this Agreement, in whole or in part, without the prior written consent of the other party.",
  },
  {
    label: "Non-Compete + Exclusivity",
    text: "Distributor receives the sole and exclusive right to market the Products in the Territory and shall not manufacture, market, or sell any competing products during the Term.",
  },
  {
    label: "Cap On Liability",
    text: "In no event shall either party's aggregate liability arising under this Agreement exceed the total fees actually paid by Customer during the preceding twelve (12) months.",
  },
];
